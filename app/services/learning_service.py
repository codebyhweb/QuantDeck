"""Orchestrator service for Phase 4 adaptive learning (Sections 4, 16, 17, 21, 23, 25, 27).

Coordinates:
- Point-in-time snapshot collection & audit logging.
- Outcome tracking and incremental updates via Phase 3 execution simulation.
- Small-sample protected rolling statistics.
- Out-of-Distribution detection & empirical probability calibration.
- Chronological walk-forward validation against baseline.
- Model lifecycle management (CANDIDATE -> VALIDATED -> ACTIVE / REJECTED / RETIRED).
- Concept and performance drift monitoring.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from app.backtest.execution import bars_from_frame
from app.backtest.models import CandleBar
from app.backtest.pnl import spec_from_symbol_row
from app.backtest.settings import BacktestSettings
from app.database.repositories import Repositories
from app.learning.assessor import AdaptiveSignalAssessor
from app.learning.drift import evaluate_drift
from app.learning.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_from_decision,
    features_to_vector,
)
from app.learning.lifecycle import ModelLifecycleManager
from app.learning.model import StatisticalCalibrator
from app.learning.models import (
    DriftReport,
    EvidenceStatus,
    LearnedAssessment,
    MarketRegime,
    ModelMetadata,
    ModelStatus,
    OutcomeStatus,
    ReliabilityStats,
    SignalOutcome,
    SignalSnapshot,
    ValidationFoldResult,
)
from app.learning.outcomes import (
    OUTCOME_MODEL_VERSION,
    evaluate_signal_outcome,
)
from app.learning.regime import classify_from_context_snapshot
from app.learning.settings import LearningSettings
from app.learning.statistics import calculate_group_statistics
from app.learning.validation import (
    ValidationDataset,
    build_validation_dataset,
    run_chronological_walk_forward,
)
from app.logging_config import get_logger
from app.signals.models import SignalDecision
from app.timeutils import utc_now

logger = get_logger(__name__)


class LearningService:
    """Core domain service orchestrating the Phase 4 learning lifecycle."""

    def __init__(self, repos: Repositories, settings: LearningSettings) -> None:
        self.repos = repos
        self.settings = settings
        self.settings.models_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Signal Snapshot & Assessment
    # -----------------------------------------------------------------------
    def record_and_assess_decision(
        self, decision: SignalDecision, signal_uuid: str
    ) -> LearnedAssessment:
        """Capture decision-time snapshot and return an evidence-based assessment.

        NEVER alters the baseline BUY/SELL/WAIT decision or score.
        """
        # Fetch point-in-time historical stats strictly before this decision
        historical_stats = self.get_historical_stats(
            symbol=decision.symbol,
            before_timestamp=decision.candle_timestamp,
        )

        snapshot = extract_from_decision(decision, signal_uuid, historical_stats)

        # Persist feature snapshot
        self.repos.learning.save_features(snapshot, FEATURE_SCHEMA_VERSION)

        # Initialize pending outcome row if actionable
        if decision.is_actionable and decision.plan is not None:
            initial_outcome = SignalOutcome(
                signal_uuid=signal_uuid,
                status=OutcomeStatus.OPEN_FOR_EVALUATION,
                entry_price=decision.plan.reference_entry,
                exit_price=None,
                exit_timestamp=None,
                exit_reason=None,
                horizon_bars=self.settings.evaluation_horizon,
                bars_held=0,
                gross_pnl=None,
                net_pnl=None,
                r_multiple=None,
                outcome_model_version=OUTCOME_MODEL_VERSION,
                evaluated_at=utc_now(),
            )
            self.repos.learning.save_outcome(initial_outcome)

        # Load active model if deployed
        active_meta = self.repos.learning.get_active_model()
        calibrator: StatisticalCalibrator | None = None
        if active_meta is not None:
            try:
                calibrator = StatisticalCalibrator.load(active_meta.artifact_path)
            except Exception as e:
                logger.warning("Failed to load active model artifact %s: %s", active_meta.artifact_path, e)

        assessor = AdaptiveSignalAssessor(
            active_model=active_meta,
            calibrator=calibrator,
            min_samples=self.settings.min_samples,
        )
        assessment = assessor.assess_decision(decision, signal_uuid, historical_stats)

        # Audit log entry
        self.repos.learning.save_audit_event(
            event_type="SIGNAL_ASSESSMENT",
            entity_uuid=signal_uuid,
            payload={
                "baseline_signal": decision.signal_type,
                "baseline_score": decision.score,
                "regime": assessment.regime.value,
                "evidence_status": assessment.evidence_status.value,
                "estimated_probability": assessment.estimated_probability,
                "model_version": assessment.model_version,
            },
        )
        return assessment

    # -----------------------------------------------------------------------
    # Outcome Tracking & Batch Updates
    # -----------------------------------------------------------------------
    def update_outcomes(self, limit: int | None = None) -> dict[str, int]:
        """Update pending signals using subsequently available market candles."""
        pending_signals = self.repos.learning.get_signals_pending_evaluation()
        if limit:
            pending_signals = pending_signals[:limit]

        counts = {
            "evaluated": 0,
            "wins": 0,
            "losses": 0,
            "expired": 0,
            "still_open": 0,
            "invalid": 0,
        }

        for sig in pending_signals:
            sig_uuid = sig["uuid"]
            symbol = sig["symbol"]
            timeframe = sig["timeframe"]
            decision_time = sig["candle_timestamp"]

            # Query subsequent candles strictly AFTER the signal candle
            candle_rows = self.repos.candles.list_candles(
                symbol=symbol,
                timeframe=timeframe,
                since=decision_time,
                limit=self.settings.evaluation_horizon + 10,
            )

            # Exclude the signal candle itself (strictly subsequent bars)
            subsequent_rows = [c for c in candle_rows if c.timestamp > decision_time]
            if not subsequent_rows:
                counts["still_open"] += 1
                continue

            subsequent_bars = [
                CandleBar(
                    timestamp=c.timestamp,
                    open=float(c.open),
                    high=float(c.high),
                    low=float(c.low),
                    close=float(c.close),
                    spread=float(c.spread or 0.0),
                )
                for c in subsequent_rows
            ]

            sym_row = self.repos.symbols.get(symbol)
            spec = spec_from_symbol_row(sym_row, symbol)
            bt_settings = BacktestSettings(
                max_trade_bars=self.settings.evaluation_horizon,
                spread_model="candle",
                slippage_points=0.0,
            )

            direction = "LONG" if sig["signal_type"] == "BUY" else "SHORT"
            outcome = evaluate_signal_outcome(
                signal_uuid=sig_uuid,
                direction=direction,
                reference_entry=sig["reference_entry_price"],
                stop_loss=sig["stop_loss"],
                take_profit=sig["take_profit"],
                signal_score=sig["signal_score"],
                entry_timestamp=decision_time,
                subsequent_bars=subsequent_bars,
                horizon_bars=self.settings.evaluation_horizon,
                spec=spec,
                settings=bt_settings,
                spread_points=float(sig["context_snapshot"].get("spread_points") or 0.0),
                evaluated_at=utc_now(),
            )

            self.repos.learning.save_outcome(outcome)
            counts["evaluated"] += 1

            if outcome.status == OutcomeStatus.WIN:
                counts["wins"] += 1
            elif outcome.status == OutcomeStatus.LOSS:
                counts["losses"] += 1
            elif outcome.status == OutcomeStatus.EXPIRED:
                counts["expired"] += 1
            elif outcome.status == OutcomeStatus.OPEN_FOR_EVALUATION:
                counts["still_open"] += 1
            elif outcome.status == OutcomeStatus.INVALID_DATA:
                counts["invalid"] += 1

        return counts

    # -----------------------------------------------------------------------
    # Historical Performance Memory
    # -----------------------------------------------------------------------
    def get_historical_stats(
        self,
        symbol: str | None = None,
        before_timestamp: datetime | None = None,
    ) -> ReliabilityStats:
        """Calculate small-sample protected historical statistics."""
        outcomes = self.repos.learning.list_outcomes()
        if before_timestamp is not None:
            # Filter strictly to outcomes whose decision and exit finished before cutoff
            snapshots = {s.signal_uuid: s for s in self.repos.learning.list_snapshots(symbol=symbol)}
            filtered: list[SignalOutcome] = []
            for o in outcomes:
                s = snapshots.get(o.signal_uuid)
                if s is not None and s.candle_timestamp < before_timestamp:
                    if o.exit_timestamp is None or o.exit_timestamp <= before_timestamp:
                        filtered.append(o)
            outcomes = filtered
        elif symbol is not None:
            snapshots = {s.signal_uuid: s for s in self.repos.learning.list_snapshots(symbol=symbol)}
            outcomes = [o for o in outcomes if o.signal_uuid in snapshots]

        label = symbol or "GLOBAL"
        return calculate_group_statistics(
            outcomes,
            group_label=label,
            min_samples=self.settings.min_samples,
        )

    # -----------------------------------------------------------------------
    # Training & Calibration
    # -----------------------------------------------------------------------
    def train_candidate(self) -> ModelMetadata:
        """Train an interpretable probability calibrator on finalized observations."""
        snapshots = self.repos.learning.list_snapshots()
        outcomes = self.repos.learning.list_outcomes()
        dataset = build_validation_dataset(snapshots, outcomes)

        n_samples = len(dataset.snapshots)
        if n_samples < self.settings.min_train_samples:
            raise ValueError(
                f"Insufficient finalized training observations: {n_samples} available, "
                f"minimum {self.settings.min_train_samples} required."
            )

        model_uuid = str(uuid.uuid4())
        x_raw = np.array(
            [features_to_vector(s.features, FEATURE_NAMES) for s in dataset.snapshots],
            dtype=np.float64,
        )
        y_vec = np.array(
            [1.0 if o.status == OutcomeStatus.WIN else 0.0 for o in dataset.outcomes],
            dtype=np.float64,
        )

        calibrator = StatisticalCalibrator.fit(
            x_raw,
            y_vec,
            feature_names=FEATURE_NAMES,
            model_version=self.settings.model_version,
        )

        metrics = calibrator.evaluate(x_raw, y_vec)
        base_rate = float(np.mean(y_vec))
        metrics["base_rate"] = base_rate
        metrics["baseline_brier"] = float(np.mean((base_rate - y_vec) ** 2))

        artifact_path = str(self.settings.models_dir / f"model_{model_uuid}.json")
        calibrator.save(artifact_path)

        now = utc_now()
        config_hash = hashlib.sha256(
            f"{self.settings.model_version}:{self.settings.min_samples}:{self.settings.evaluation_horizon}".encode(
                "utf-8"
            )
        ).hexdigest()[:16]

        meta = ModelMetadata(
            model_uuid=model_uuid,
            model_version=self.settings.model_version,
            status=ModelStatus.CANDIDATE,
            training_start=dataset.snapshots[0].candle_timestamp,
            training_end=dataset.snapshots[-1].candle_timestamp,
            training_samples=n_samples,
            validation_samples=0,
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            target_definition=f"WIN_WITHIN_{self.settings.evaluation_horizon}_BARS",
            strategy_version="1.0.0",
            config_hash=config_hash,
            metrics=metrics,
            artifact_path=artifact_path,
            created_at=now,
        )

        self.repos.learning.save_model(meta)
        self.repos.learning.save_audit_event(
            event_type="MODEL_TRAINED",
            entity_uuid=model_uuid,
            payload={"samples": n_samples, "metrics": metrics},
        )
        return meta

    # -----------------------------------------------------------------------
    # Chronological Walk-Forward Validation
    # -----------------------------------------------------------------------
    def validate_candidate(
        self, model_uuid: str
    ) -> tuple[bool, list[ValidationFoldResult], ModelMetadata]:
        """Run chronological walk-forward validation and baseline comparison."""
        model = self.repos.learning.get_model(model_uuid)
        if model is None:
            raise ValueError(f"Model {model_uuid} not found.")

        snapshots = self.repos.learning.list_snapshots()
        outcomes = self.repos.learning.list_outcomes()
        dataset = build_validation_dataset(snapshots, outcomes)

        passed, folds, reasons = run_chronological_walk_forward(
            dataset,
            num_folds=3,
            min_train_samples=self.settings.min_train_samples,
            min_val_samples=self.settings.min_validation_samples,
            embargo_bars=self.settings.evaluation_horizon,
        )

        avg_cand_brier = float(np.mean([f.brier_score for f in folds])) if folds else 1.0
        avg_base_brier = float(np.mean([f.baseline_brier_score for f in folds])) if folds else 1.0
        avg_log_loss = float(np.mean([f.log_loss for f in folds])) if folds else 1.0
        total_val_samples = sum(f.val_samples for f in folds)

        for f in folds:
            self.repos.learning.save_evaluation(
                model_uuid=model_uuid,
                fold_index=f.fold_index,
                train_start=f.train_start,
                train_end=f.train_end,
                val_start=f.val_start,
                val_end=f.val_end,
                train_samples=f.train_samples,
                val_samples=f.val_samples,
                metrics={
                    "brier_score": f.brier_score,
                    "log_loss": f.log_loss,
                    "accuracy": f.accuracy,
                    "win_rate": f.win_rate,
                    "expectancy_r": f.expectancy_r,
                },
                baseline_metrics={"brier_score": f.baseline_brier_score},
                passed=f.passed,
            )

        new_status = ModelStatus.VALIDATED if passed else ModelStatus.REJECTED
        updated_metrics = dict(model.metrics)
        updated_metrics.update({
            "val_candidate_brier": avg_cand_brier,
            "val_baseline_brier": avg_base_brier,
            "val_log_loss": avg_log_loss,
            "val_folds": len(folds),
        })

        updated_model = ModelMetadata(
            model_uuid=model.model_uuid,
            model_version=model.model_version,
            status=new_status,
            training_start=model.training_start,
            training_end=model.training_end,
            training_samples=model.training_samples,
            validation_samples=total_val_samples,
            feature_schema_version=model.feature_schema_version,
            target_definition=model.target_definition,
            strategy_version=model.strategy_version,
            config_hash=model.config_hash,
            metrics=updated_metrics,
            artifact_path=model.artifact_path,
            rejection_reason=None if passed else "; ".join(reasons),
            promoted_at=model.promoted_at,
            retired_at=model.retired_at,
            created_at=model.created_at,
        )
        self.repos.learning.save_model(updated_model)
        self.repos.learning.save_audit_event(
            event_type="MODEL_VALIDATED",
            entity_uuid=model_uuid,
            payload={"passed": passed, "reasons": reasons},
        )
        return passed, folds, updated_model

    # -----------------------------------------------------------------------
    # Promotion & Rollback
    # -----------------------------------------------------------------------
    def promote_candidate(self, model_uuid: str) -> ModelMetadata:
        """Promote a validated model to ACTIVE."""
        candidate = self.repos.learning.get_model(model_uuid)
        if candidate is None:
            raise ValueError(f"Model {model_uuid} not found.")

        ok, msg = ModelLifecycleManager.validate_candidate_for_promotion(
            candidate, min_validation_samples=self.settings.min_validation_samples
        )
        if not ok:
            raise ValueError(f"Promotion rejected: {msg}")

        current_active = self.repos.learning.get_active_model()
        promoted, retired = ModelLifecycleManager.promote_model(
            candidate, current_active, now=utc_now()
        )

        self.repos.learning.save_model(promoted)
        if retired is not None:
            self.repos.learning.save_model(retired)

        self.repos.learning.save_audit_event(
            event_type="MODEL_PROMOTED",
            entity_uuid=model_uuid,
            payload={
                "version": promoted.model_version,
                "retired_model": retired.model_uuid if retired else None,
            },
        )
        return promoted

    def rollback_model(self, model_uuid: str, reason: str = "Operator rollback") -> ModelMetadata:
        """Rollback to a previously validated model version."""
        target = self.repos.learning.get_model(model_uuid)
        if target is None:
            raise ValueError(f"Target rollback model {model_uuid} not found.")

        current_active = self.repos.learning.get_active_model()
        restored, retired = ModelLifecycleManager.rollback_to_model(
            target, current_active, reason=reason, now=utc_now()
        )

        self.repos.learning.save_model(restored)
        if retired is not None:
            self.repos.learning.save_model(retired)

        self.repos.learning.save_audit_event(
            event_type="MODEL_ROLLBACK",
            entity_uuid=model_uuid,
            payload={"reason": reason, "retired_model": retired.model_uuid if retired else None},
        )
        return restored

    # -----------------------------------------------------------------------
    # Drift Monitoring
    # -----------------------------------------------------------------------
    def run_drift_monitoring(self) -> DriftReport:
        """Run performance and concept drift evaluation."""
        outcomes = self.repos.learning.list_outcomes()
        report = evaluate_drift(
            outcomes,
            window_samples=self.settings.drift_window,
            min_samples=self.settings.min_validation_samples,
            now=utc_now(),
        )
        self.repos.learning.save_drift_report(report)
        self.repos.learning.save_audit_event(
            event_type="DRIFT_MONITORED",
            entity_uuid=report.report_uuid,
            payload={"status": report.status.value, "summary": report.summary},
        )
        return report

    # -----------------------------------------------------------------------
    # CLI Status & Diagnostics
    # -----------------------------------------------------------------------
    def get_status_summary(self) -> dict[str, Any]:
        """Aggregate summary statistics for learning-status CLI."""
        counts = self.repos.learning.count_summary()
        active = self.repos.learning.get_active_model()
        latest_drift = self.repos.learning.get_latest_drift_report()
        global_stats = self.get_historical_stats()

        return {
            "features_recorded": counts["features_count"],
            "outcomes_total": counts["outcomes_count"],
            "outcomes_completed": counts["completed_outcomes"],
            "outcomes_pending": counts["pending_outcomes"],
            "models_total": counts["models_count"],
            "active_model": (
                {
                    "uuid": active.model_uuid,
                    "version": active.model_version,
                    "promoted_at": str(active.promoted_at),
                    "training_samples": active.training_samples,
                    "validation_samples": active.validation_samples,
                }
                if active
                else None
            ),
            "historical_baseline": {
                "sample_size": global_stats.sample_size,
                "win_rate": global_stats.win_rate,
                "ci_lower": global_stats.ci_lower,
                "ci_upper": global_stats.ci_upper,
                "expectancy_r": global_stats.expectancy,
                "evidence_status": global_stats.evidence_status.value,
            },
            "latest_drift": (
                {
                    "status": latest_drift.status.value,
                    "summary": latest_drift.summary,
                    "created_at": str(latest_drift.created_at),
                }
                if latest_drift
                else None
            ),
        }
