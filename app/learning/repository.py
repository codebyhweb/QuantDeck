"""Database repository for Phase 4 adaptive learning tables.

Handles transactional persistence and retrieval for:
- Signal feature snapshots (learning_signal_features)
- Subsequent outcomes (learning_outcomes)
- Model metadata and lifecycle states (learning_models)
- Chronological evaluations (learning_evaluations)
- Audit log events (learning_audit_log)
- Drift reports (learning_drift_reports)
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any, Mapping, Sequence

from app.database.connection import Database
from app.errors import DatabaseError
from app.learning.features import deserialize_features, serialize_features
from app.learning.models import (
    DriftReport,
    DriftStatus,
    MarketRegime,
    ModelMetadata,
    ModelStatus,
    OutcomeStatus,
    SignalOutcome,
    SignalSnapshot,
)
from app.timeutils import from_db, to_db, utc_now


class LearningRepository:
    """Reads and writes Phase 4 learning tables in SQLite."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # -----------------------------------------------------------------------
    # Signal Feature Snapshots
    # -----------------------------------------------------------------------
    def save_features(
        self, snapshot: SignalSnapshot, model_version: str | None = None
    ) -> None:
        """Insert or ignore feature snapshot for a signal (idempotent)."""
        sql = """
        INSERT INTO learning_signal_features (
            signal_uuid, symbol, timeframe, candle_timestamp, generated_at,
            direction, signal_score, regime, session, features_json,
            model_version, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(signal_uuid) DO NOTHING
        """
        now_str = to_db(utc_now())
        features_str = serialize_features(snapshot.features)
        with self.db.transaction():
            self.db.execute(
                sql,
                (
                    snapshot.signal_uuid,
                    snapshot.symbol,
                    snapshot.timeframe,
                    to_db(snapshot.candle_timestamp),
                    to_db(snapshot.generated_at),
                    snapshot.direction,
                    snapshot.signal_score,
                    snapshot.regime.value,
                    snapshot.session,
                    features_str,
                    model_version or snapshot.model_version,
                    now_str,
                ),
            )

    def save_features_many(
        self, snapshots: Sequence[SignalSnapshot], model_version: str | None = None
    ) -> int:
        """Insert batch of feature snapshots idempotently. Returns count inserted."""
        if not snapshots:
            return 0
        sql = """
        INSERT INTO learning_signal_features (
            signal_uuid, symbol, timeframe, candle_timestamp, generated_at,
            direction, signal_score, regime, session, features_json,
            model_version, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(signal_uuid) DO NOTHING
        """
        now_str = to_db(utc_now())
        rows = [
            (
                s.signal_uuid,
                s.symbol,
                s.timeframe,
                to_db(s.candle_timestamp),
                to_db(s.generated_at),
                s.direction,
                s.signal_score,
                s.regime.value,
                s.session,
                serialize_features(s.features),
                model_version or s.model_version,
                now_str,
            )
            for s in snapshots
        ]
        with self.db.transaction():
            cursor = self.db.executemany(sql, rows)
            return int(cursor.rowcount or 0)

    def get_features(self, signal_uuid: str) -> SignalSnapshot | None:
        """Fetch a single feature snapshot by signal UUID."""
        sql = """
        SELECT signal_uuid, symbol, timeframe, candle_timestamp, generated_at,
               direction, signal_score, regime, session, features_json, model_version
        FROM learning_signal_features
        WHERE signal_uuid = ?
        """
        row = self.db.query_one(sql, (signal_uuid,))
        if row is None:
            return None
        return SignalSnapshot(
            signal_uuid=row["signal_uuid"],
            symbol=row["symbol"],
            timeframe=row["timeframe"],
            candle_timestamp=from_db(row["candle_timestamp"]),
            generated_at=from_db(row["generated_at"]),
            direction=row["direction"],
            signal_score=row["signal_score"],
            regime=MarketRegime(row["regime"]),
            session=row["session"],
            features=deserialize_features(row["features_json"]),
            model_version=row["model_version"],
        )

    def list_snapshots(
        self,
        symbol: str | None = None,
        timeframe: str | None = None,
        limit: int | None = None,
    ) -> list[SignalSnapshot]:
        """Fetch chronological snapshots, optionally filtered."""
        clauses = []
        params: list[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = f"LIMIT {int(limit)}" if limit else ""
        sql = f"""
        SELECT signal_uuid, symbol, timeframe, candle_timestamp, generated_at,
               direction, signal_score, regime, session, features_json, model_version
        FROM learning_signal_features
        {where}
        ORDER BY candle_timestamp ASC
        {lim}
        """
        rows = self.db.query(sql, params)
        return [
            SignalSnapshot(
                signal_uuid=r["signal_uuid"],
                symbol=r["symbol"],
                timeframe=r["timeframe"],
                candle_timestamp=from_db(r["candle_timestamp"]),
                generated_at=from_db(r["generated_at"]),
                direction=r["direction"],
                signal_score=r["signal_score"],
                regime=MarketRegime(r["regime"]),
                session=r["session"],
                features=deserialize_features(r["features_json"]),
                model_version=r["model_version"],
            )
            for r in rows
        ]

    # -----------------------------------------------------------------------
    # Signal Outcomes
    # -----------------------------------------------------------------------
    def save_outcome(self, outcome: SignalOutcome) -> None:
        """Upsert a signal outcome record."""
        sql = """
        INSERT INTO learning_outcomes (
            signal_uuid, status, entry_price, exit_price, exit_timestamp,
            exit_reason, horizon_bars, bars_held, gross_pnl, net_pnl,
            r_multiple, outcome_model_version, evaluated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(signal_uuid) DO UPDATE SET
            status = excluded.status,
            entry_price = excluded.entry_price,
            exit_price = excluded.exit_price,
            exit_timestamp = excluded.exit_timestamp,
            exit_reason = excluded.exit_reason,
            horizon_bars = excluded.horizon_bars,
            bars_held = excluded.bars_held,
            gross_pnl = excluded.gross_pnl,
            net_pnl = excluded.net_pnl,
            r_multiple = excluded.r_multiple,
            outcome_model_version = excluded.outcome_model_version,
            evaluated_at = excluded.evaluated_at
        """
        with self.db.transaction():
            self.db.execute(
                sql,
                (
                    outcome.signal_uuid,
                    outcome.status.value,
                    outcome.entry_price,
                    outcome.exit_price,
                    to_db(outcome.exit_timestamp) if outcome.exit_timestamp else None,
                    outcome.exit_reason,
                    outcome.horizon_bars,
                    outcome.bars_held,
                    outcome.gross_pnl,
                    outcome.net_pnl,
                    outcome.r_multiple,
                    outcome.outcome_model_version,
                    to_db(outcome.evaluated_at),
                ),
            )

    def save_outcomes_many(self, outcomes: Sequence[SignalOutcome]) -> int:
        """Batch upsert signal outcomes."""
        if not outcomes:
            return 0
        sql = """
        INSERT INTO learning_outcomes (
            signal_uuid, status, entry_price, exit_price, exit_timestamp,
            exit_reason, horizon_bars, bars_held, gross_pnl, net_pnl,
            r_multiple, outcome_model_version, evaluated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(signal_uuid) DO UPDATE SET
            status = excluded.status,
            entry_price = excluded.entry_price,
            exit_price = excluded.exit_price,
            exit_timestamp = excluded.exit_timestamp,
            exit_reason = excluded.exit_reason,
            horizon_bars = excluded.horizon_bars,
            bars_held = excluded.bars_held,
            gross_pnl = excluded.gross_pnl,
            net_pnl = excluded.net_pnl,
            r_multiple = excluded.r_multiple,
            outcome_model_version = excluded.outcome_model_version,
            evaluated_at = excluded.evaluated_at
        """
        rows = [
            (
                o.signal_uuid,
                o.status.value,
                o.entry_price,
                o.exit_price,
                to_db(o.exit_timestamp) if o.exit_timestamp else None,
                o.exit_reason,
                o.horizon_bars,
                o.bars_held,
                o.gross_pnl,
                o.net_pnl,
                o.r_multiple,
                o.outcome_model_version,
                to_db(o.evaluated_at),
            )
            for o in outcomes
        ]
        with self.db.transaction():
            self.db.executemany(sql, rows)
            return len(rows)

    def get_outcome(self, signal_uuid: str) -> SignalOutcome | None:
        """Fetch outcome for a signal UUID."""
        sql = """
        SELECT signal_uuid, status, entry_price, exit_price, exit_timestamp,
               exit_reason, horizon_bars, bars_held, gross_pnl, net_pnl,
               r_multiple, outcome_model_version, evaluated_at
        FROM learning_outcomes
        WHERE signal_uuid = ?
        """
        row = self.db.query_one(sql, (signal_uuid,))
        if row is None:
            return None
        return SignalOutcome(
            signal_uuid=row["signal_uuid"],
            status=OutcomeStatus(row["status"]),
            entry_price=row["entry_price"],
            exit_price=row["exit_price"],
            exit_timestamp=from_db(row["exit_timestamp"]) if row["exit_timestamp"] else None,
            exit_reason=row["exit_reason"],
            horizon_bars=row["horizon_bars"],
            bars_held=row["bars_held"],
            gross_pnl=row["gross_pnl"],
            net_pnl=row["net_pnl"],
            r_multiple=row["r_multiple"],
            outcome_model_version=row["outcome_model_version"],
            evaluated_at=from_db(row["evaluated_at"]),
        )

    def list_outcomes(
        self, status: OutcomeStatus | None = None, limit: int | None = None
    ) -> list[SignalOutcome]:
        """List outcomes, optionally filtered by status."""
        where = "WHERE status = ?" if status else ""
        params = [status.value] if status else []
        lim = f"LIMIT {int(limit)}" if limit else ""
        sql = f"""
        SELECT signal_uuid, status, entry_price, exit_price, exit_timestamp,
               exit_reason, horizon_bars, bars_held, gross_pnl, net_pnl,
               r_multiple, outcome_model_version, evaluated_at
        FROM learning_outcomes
        {where}
        ORDER BY evaluated_at ASC
        {lim}
        """
        rows = self.db.query(sql, params)
        return [
            SignalOutcome(
                signal_uuid=r["signal_uuid"],
                status=OutcomeStatus(r["status"]),
                entry_price=r["entry_price"],
                exit_price=r["exit_price"],
                exit_timestamp=from_db(r["exit_timestamp"]) if r["exit_timestamp"] else None,
                exit_reason=r["exit_reason"],
                horizon_bars=r["horizon_bars"],
                bars_held=r["bars_held"],
                gross_pnl=r["gross_pnl"],
                net_pnl=r["net_pnl"],
                r_multiple=r["r_multiple"],
                outcome_model_version=r["outcome_model_version"],
                evaluated_at=from_db(r["evaluated_at"]),
            )
            for r in rows
        ]

    def count_outcomes(self, status: OutcomeStatus | None = None) -> int:
        """Count outcome records in learning_outcomes."""
        if status:
            return int(
                self.db.scalar(
                    "SELECT COUNT(*) FROM learning_outcomes WHERE status = ?",
                    (status.value,),
                    default=0,
                )
            )
        return int(self.db.scalar("SELECT COUNT(*) FROM learning_outcomes", default=0))

    def get_signals_pending_evaluation(self) -> list[dict[str, Any]]:
        """Return actionable BUY/SELL signals needing outcome evaluation.

        Finds signals that either have no outcome row or have status in
        ('PENDING', 'OPEN_FOR_EVALUATION').
        """
        sql = """
        SELECT s.uuid, s.symbol, s.timeframe, s.signal_type, s.signal_score,
               s.candle_timestamp, s.reference_entry_price, s.stop_loss,
               s.take_profit, s.risk_reward_ratio, s.context_json,
               lo.status, lo.bars_held
        FROM signals s
        LEFT JOIN learning_outcomes lo ON s.uuid = lo.signal_uuid
        WHERE s.signal_type IN ('BUY', 'SELL')
          AND s.reference_entry_price IS NOT NULL
          AND s.stop_loss IS NOT NULL
          AND s.take_profit IS NOT NULL
          AND (lo.status IS NULL OR lo.status IN ('PENDING', 'OPEN_FOR_EVALUATION'))
        ORDER BY s.candle_timestamp ASC
        """
        rows = self.db.query(sql)
        results = []
        for r in rows:
            results.append({
                "uuid": r["uuid"],
                "symbol": r["symbol"],
                "timeframe": r["timeframe"],
                "signal_type": r["signal_type"],
                "signal_score": r["signal_score"],
                "candle_timestamp": from_db(r["candle_timestamp"]),
                "reference_entry_price": float(r["reference_entry_price"]),
                "stop_loss": float(r["stop_loss"]),
                "take_profit": float(r["take_profit"]),
                "risk_reward_ratio": float(r["risk_reward_ratio"]),
                "context_snapshot": json.loads(r["context_json"]) if r["context_json"] else {},
                "outcome_status": r["status"],
                "bars_held": r["bars_held"] or 0,
            })
        return results

    # -----------------------------------------------------------------------
    # Learning Models & Lifecycle
    # -----------------------------------------------------------------------
    def save_model(self, model: ModelMetadata) -> None:
        """Insert or replace model metadata."""
        sql = """
        INSERT INTO learning_models (
            model_uuid, model_version, status, training_start, training_end,
            training_samples, validation_samples, feature_schema_version,
            target_definition, strategy_version, config_hash, metrics_json,
            artifact_path, rejection_reason, promoted_at, retired_at, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(model_uuid) DO UPDATE SET
            status = excluded.status,
            rejection_reason = excluded.rejection_reason,
            promoted_at = excluded.promoted_at,
            retired_at = excluded.retired_at,
            metrics_json = excluded.metrics_json
        """
        with self.db.transaction():
            self.db.execute(
                sql,
                (
                    model.model_uuid,
                    model.model_version,
                    model.status.value,
                    to_db(model.training_start),
                    to_db(model.training_end),
                    model.training_samples,
                    model.validation_samples,
                    model.feature_schema_version,
                    model.target_definition,
                    model.strategy_version,
                    model.config_hash,
                    json.dumps(model.metrics),
                    model.artifact_path,
                    model.rejection_reason,
                    to_db(model.promoted_at) if model.promoted_at else None,
                    to_db(model.retired_at) if model.retired_at else None,
                    to_db(model.created_at),
                ),
            )

    def get_model(self, model_uuid: str) -> ModelMetadata | None:
        """Fetch model metadata by UUID."""
        sql = """
        SELECT model_uuid, model_version, status, training_start, training_end,
               training_samples, validation_samples, feature_schema_version,
               target_definition, strategy_version, config_hash, metrics_json,
               artifact_path, rejection_reason, promoted_at, retired_at, created_at
        FROM learning_models
        WHERE model_uuid = ?
        """
        row = self.db.query_one(sql, (model_uuid,))
        if row is None:
            return None
        return self._row_to_model(row)

    def get_active_model(self) -> ModelMetadata | None:
        """Fetch currently active model metadata."""
        sql = """
        SELECT model_uuid, model_version, status, training_start, training_end,
               training_samples, validation_samples, feature_schema_version,
               target_definition, strategy_version, config_hash, metrics_json,
               artifact_path, rejection_reason, promoted_at, retired_at, created_at
        FROM learning_models
        WHERE status = 'ACTIVE'
        ORDER BY promoted_at DESC
        LIMIT 1
        """
        row = self.db.query_one(sql)
        return None if row is None else self._row_to_model(row)

    def list_models(self) -> list[ModelMetadata]:
        """List all models ordered chronologically."""
        sql = """
        SELECT model_uuid, model_version, status, training_start, training_end,
               training_samples, validation_samples, feature_schema_version,
               target_definition, strategy_version, config_hash, metrics_json,
               artifact_path, rejection_reason, promoted_at, retired_at, created_at
        FROM learning_models
        ORDER BY created_at DESC
        """
        rows = self.db.query(sql)
        return [self._row_to_model(r) for r in rows]

    def _row_to_model(self, r: sqlite3.Row) -> ModelMetadata:
        return ModelMetadata(
            model_uuid=r["model_uuid"],
            model_version=r["model_version"],
            status=ModelStatus(r["status"]),
            training_start=from_db(r["training_start"]),
            training_end=from_db(r["training_end"]),
            training_samples=r["training_samples"],
            validation_samples=r["validation_samples"],
            feature_schema_version=r["feature_schema_version"],
            target_definition=r["target_definition"],
            strategy_version=r["strategy_version"],
            config_hash=r["config_hash"],
            metrics=json.loads(r["metrics_json"]) if r["metrics_json"] else {},
            artifact_path=r["artifact_path"],
            rejection_reason=r["rejection_reason"],
            promoted_at=from_db(r["promoted_at"]) if r["promoted_at"] else None,
            retired_at=from_db(r["retired_at"]) if r["retired_at"] else None,
            created_at=from_db(r["created_at"]),
        )

    # -----------------------------------------------------------------------
    # Evaluations & Auditing
    # -----------------------------------------------------------------------
    def save_evaluation(
        self,
        model_uuid: str,
        fold_index: int,
        train_start: datetime,
        train_end: datetime,
        val_start: datetime,
        val_end: datetime,
        train_samples: int,
        val_samples: int,
        metrics: Mapping[str, Any],
        baseline_metrics: Mapping[str, Any],
        passed: bool,
    ) -> None:
        """Record a validation run in learning_evaluations."""
        sql = """
        INSERT INTO learning_evaluations (
            model_uuid, fold_index, train_start, train_end, val_start, val_end,
            train_samples, val_samples, metrics_json, baseline_metrics_json,
            passed, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self.db.transaction():
            self.db.execute(
                sql,
                (
                    model_uuid,
                    fold_index,
                    to_db(train_start),
                    to_db(train_end),
                    to_db(val_start),
                    to_db(val_end),
                    train_samples,
                    val_samples,
                    json.dumps(metrics),
                    json.dumps(baseline_metrics),
                    1 if passed else 0,
                    to_db(utc_now()),
                ),
            )

    def save_audit_event(
        self, event_type: str, entity_uuid: str | None, payload: Mapping[str, Any]
    ) -> None:
        """Append an event to the immutable learning audit log."""
        sql = """
        INSERT INTO learning_audit_log (event_type, model_uuid, details, created_at)
        VALUES (?, ?, ?, ?)
        """
        with self.db.transaction():
            self.db.execute(
                sql,
                (event_type, entity_uuid, json.dumps(payload), to_db(utc_now())),
            )

    # -----------------------------------------------------------------------
    # Drift Reports
    # -----------------------------------------------------------------------
    def save_drift_report(self, report: DriftReport) -> None:
        """Persist a drift monitoring report."""
        sql = """
        INSERT INTO learning_drift_reports (
            report_uuid, status, window_samples, reference_samples,
            metrics_json, summary, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """
        full_metrics = dict(report.metrics)
        full_metrics.update({
            "recent_win_rate": report.recent_win_rate,
            "reference_win_rate": report.reference_win_rate,
            "win_rate_delta": report.win_rate_delta,
            "recent_expectancy": report.recent_expectancy,
            "reference_expectancy": report.reference_expectancy,
            "expectancy_delta": report.expectancy_delta,
        })
        with self.db.transaction():
            self.db.execute(
                sql,
                (
                    report.report_uuid,
                    report.status.value,
                    report.window_samples,
                    report.reference_samples,
                    json.dumps(full_metrics),
                    report.summary,
                    to_db(report.created_at),
                ),
            )

    def get_latest_drift_report(self) -> DriftReport | None:
        """Fetch the most recent drift report."""
        sql = """
        SELECT report_uuid, status, window_samples, reference_samples,
               metrics_json, summary, created_at
        FROM learning_drift_reports
        ORDER BY created_at DESC
        LIMIT 1
        """
        r = self.db.query_one(sql)
        if r is None:
            return None
        m = json.loads(r["metrics_json"]) if r["metrics_json"] else {}
        return DriftReport(
            report_uuid=r["report_uuid"],
            status=DriftStatus(r["status"]),
            window_samples=r["window_samples"],
            reference_samples=r["reference_samples"],
            recent_win_rate=m.get("recent_win_rate"),
            reference_win_rate=m.get("reference_win_rate"),
            win_rate_delta=m.get("win_rate_delta"),
            recent_expectancy=m.get("recent_expectancy"),
            reference_expectancy=m.get("reference_expectancy"),
            expectancy_delta=m.get("expectancy_delta"),
            metrics=m,
            summary=r["summary"],
            created_at=from_db(r["created_at"]),
        )

    def count_summary(self) -> dict[str, int]:
        """Summary count of learning records across tables."""
        feat_count = int(self.db.scalar("SELECT COUNT(*) FROM learning_signal_features") or 0)
        outcomes_count = int(self.db.scalar("SELECT COUNT(*) FROM learning_outcomes") or 0)
        completed_count = int(self.db.scalar(
            "SELECT COUNT(*) FROM learning_outcomes WHERE status IN ('WIN', 'LOSS', 'BREAK_EVEN', 'EXPIRED')"
        ) or 0)
        pending_count = int(self.db.scalar(
            "SELECT COUNT(*) FROM learning_outcomes WHERE status IN ('PENDING', 'OPEN_FOR_EVALUATION')"
        ) or 0)
        models_count = int(self.db.scalar("SELECT COUNT(*) FROM learning_models") or 0)
        return {
            "features_count": feat_count,
            "outcomes_count": outcomes_count,
            "completed_outcomes": completed_count,
            "pending_outcomes": pending_count,
            "models_count": models_count,
        }
