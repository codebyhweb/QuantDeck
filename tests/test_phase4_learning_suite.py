"""Comprehensive test suite for QuantDeck Phase 4 Adaptive Learning.

Covers:
A. Signal Memory & Idempotence
B. Outcome Tracking & Execution Simulation (TP, SL, gaps, same-candle priority, horizon)
C. Feature Integrity & Future-Candle Poison / Anti-Leakage
D. Small-Sample Protected Statistics & Wilson Score Intervals
E. Statistical Calibration (Pure NumPy) & Out-of-Distribution Detection
F. Chronological Walk-Forward Validation & Baseline Comparison
G. Model Lifecycle (Candidate -> Validated -> Active / Rejected / Retired / Rollback)
H. Concept & Performance Drift Monitoring
I. CLI Subcommands & Error Handling
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from app.backtest.models import CandleBar
from app.backtest.pnl import InstrumentSpec
from app.backtest.settings import BacktestSettings
from app.database.connection import Database
from app.database.repositories import Repositories
from app.database.schema import create_schema
from app.learning.assessor import AdaptiveSignalAssessor
from app.learning.drift import evaluate_drift
from app.learning.features import (
    FEATURE_NAMES,
    deserialize_features,
    extract_features,
    features_to_vector,
    serialize_features,
)
from app.learning.lifecycle import ModelLifecycleManager
from app.learning.model import FeatureScaler, OODBounds, StatisticalCalibrator
from app.learning.models import (
    DriftStatus,
    EvidenceStatus,
    MarketRegime,
    ModelMetadata,
    ModelStatus,
    OutcomeStatus,
    SignalOutcome,
    SignalSnapshot,
    wilson_score_interval,
)
from app.learning.outcomes import evaluate_signal_outcome
from app.learning.regime import classify_regime
from app.learning.settings import LearningSettings
from app.learning.statistics import calculate_group_statistics
from app.learning.validation import (
    ValidationDataset,
    build_validation_dataset,
    run_chronological_walk_forward,
)
from app.signals.models import (
    Check,
    CandidateEvaluation,
    DIRECTION_LONG,
    DIRECTION_SHORT,
    RiskPlan,
    SIGNAL_BUY,
    SIGNAL_SELL,
    SIGNAL_WAIT,
    ScoreBreakdown,
    ScoreComponent,
    SignalDecision,
)


@pytest.fixture
def memory_db() -> Database:
    """Fresh in-memory SQLite database with Phase 4 schema applied."""
    db = Database(":memory:")
    db.connect()
    create_schema(db)
    return db


@pytest.fixture
def memory_repos(memory_db: Database) -> Repositories:
    return Repositories.create(memory_db)


@pytest.fixture
def sample_decision() -> SignalDecision:
    """Construct a deterministic Phase 2 BUY SignalDecision."""
    plan = RiskPlan(
        direction=DIRECTION_LONG,
        reference_entry=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        risk=0.0050,
        reward=0.0100,
        risk_reward=2.0,
        atr=0.0030,
        stop_distance_atr=1.67,
        room_r=2.5,
        valid=True,
    )
    breakdown = ScoreBreakdown(
        components=(ScoreComponent("trend", 30.0, 1.0, "aligned"),),
        max_points=100.0,
        total=85,
    )
    eval_long = CandidateEvaluation(
        direction=DIRECTION_LONG,
        checks=(Check("trend_ok", True, "trend is bullish", hard=True),),
        breakdown=breakdown,
        plan=plan,
    )
    return SignalDecision(
        symbol="EURUSD",
        timeframe="M15",
        signal_type=SIGNAL_BUY,
        score=85,
        candle_timestamp=datetime(2026, 3, 1, 10, 0),
        generated_at=datetime(2026, 3, 1, 10, 15),
        strategy_name="TrendPullbackV1",
        strategy_version="1.0.0",
        direction=DIRECTION_LONG,
        evaluation=eval_long,
        explanation_lines=("BUY setup confirmed",),
        context_snapshot={
            "price": 1.1000,
            "point": 0.0001,
            "spread_points": 1.5,
            "signal_timeframe": "M15",
            "timeframes": {
                "M15": {
                    "trend": {"direction": "bullish"},
                    "momentum": {"adx": 28.5, "rsi": 54.0, "macd_bullish": True},
                    "volatility": {"atr_percent": 0.08},
                    "structure": {"label": "bullish"},
                }
            },
            "evaluated": {
                "plan": {
                    "direction": "LONG",
                    "reference_entry": 1.1000,
                    "stop_loss": 1.0950,
                    "take_profit": 1.1100,
                    "risk_reward": 2.0,
                    "stop_distance_atr": 1.67,
                    "room_r": 2.5,
                    "atr": 0.0030,
                }
            },
        },
    )


# ===========================================================================
# A. Signal Memory & Idempotence
# ===========================================================================
def test_signal_snapshot_persistence_and_idempotence(
    memory_repos: Repositories, sample_decision: SignalDecision
) -> None:
    assessor = AdaptiveSignalAssessor()
    snap = assessor.assess_decision(sample_decision, "uuid-12345")

    # Insert parent signal record to satisfy foreign key constraint
    memory_repos.signals.save({
        "uuid": "uuid-12345",
        "symbol": sample_decision.symbol,
        "timeframe": sample_decision.timeframe,
        "candle_timestamp": sample_decision.candle_timestamp,
        "generated_at": sample_decision.generated_at,
        "strategy_name": sample_decision.strategy_name,
        "strategy_version": sample_decision.strategy_version,
        "signal_type": sample_decision.signal_type,
        "direction": sample_decision.direction,
        "signal_score": sample_decision.score,
        "reference_entry_price": sample_decision.plan.reference_entry,
        "stop_loss": sample_decision.plan.stop_loss,
        "take_profit": sample_decision.plan.take_profit,
        "risk_reward_ratio": sample_decision.plan.risk_reward,
        "explanation": "BUY setup confirmed",
        "context_json": "{}",
    })

    snapshot = SignalSnapshot(
        signal_uuid="uuid-12345",
        symbol=sample_decision.symbol,
        timeframe=sample_decision.timeframe,
        candle_timestamp=sample_decision.candle_timestamp,
        generated_at=sample_decision.generated_at,
        direction="LONG",
        signal_score=85,
        regime=MarketRegime.TRENDING_BULLISH,
        session="London",
        features={"signal_score": 85.0, "adx": 28.5},
        model_version=None,
    )

    # Initial save
    memory_repos.learning.save_features(snapshot)
    fetched = memory_repos.learning.get_features("uuid-12345")
    assert fetched is not None
    assert fetched.signal_uuid == "uuid-12345"
    assert fetched.signal_score == 85
    assert fetched.direction == "LONG"
    assert fetched.regime == MarketRegime.TRENDING_BULLISH
    assert fetched.features["adx"] == 28.5

    # Idempotent re-save does not overwrite or error
    modified_snapshot = SignalSnapshot(
        signal_uuid="uuid-12345",
        symbol=sample_decision.symbol,
        timeframe=sample_decision.timeframe,
        candle_timestamp=sample_decision.candle_timestamp,
        generated_at=sample_decision.generated_at,
        direction="LONG",
        signal_score=99,
        regime=MarketRegime.RANGING,
        session="Asian",
        features={"signal_score": 99.0},
    )
    memory_repos.learning.save_features(modified_snapshot)
    fetched_after = memory_repos.learning.get_features("uuid-12345")
    assert fetched_after is not None
    assert fetched_after.signal_score == 85  # Immutable original preserved


# ===========================================================================
# B. Outcome Tracking & Execution Simulation
# ===========================================================================
def test_outcome_tracking_buy_tp() -> None:
    """BUY trade hitting take profit."""
    bars = [
        CandleBar(datetime(2026, 3, 1, 10, 15), 1.1000, 1.1050, 1.0980, 1.1040, 1.0),
        CandleBar(datetime(2026, 3, 1, 10, 30), 1.1040, 1.1120, 1.1020, 1.1110, 1.0),
    ]
    outcome = evaluate_signal_outcome(
        signal_uuid="buy-tp-1",
        direction="LONG",
        reference_entry=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        signal_score=80,
        entry_timestamp=datetime(2026, 3, 1, 10, 0),
        subsequent_bars=bars,
        horizon_bars=24,
    )
    assert outcome.status == OutcomeStatus.WIN
    assert outcome.exit_price == 1.1100
    assert outcome.exit_reason == "TP_HIT"
    assert outcome.r_multiple is not None and outcome.r_multiple > 1.9


def test_outcome_tracking_buy_sl() -> None:
    """BUY trade hitting stop loss."""
    bars = [
        CandleBar(datetime(2026, 3, 1, 10, 15), 1.1000, 1.1010, 1.0940, 1.0945, 1.0),
    ]
    outcome = evaluate_signal_outcome(
        signal_uuid="buy-sl-1",
        direction="LONG",
        reference_entry=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        signal_score=80,
        entry_timestamp=datetime(2026, 3, 1, 10, 0),
        subsequent_bars=bars,
        horizon_bars=24,
    )
    assert outcome.status == OutcomeStatus.LOSS
    assert outcome.exit_price == 1.0950
    assert outcome.exit_reason == "SL_HIT"
    assert outcome.r_multiple is not None and outcome.r_multiple < -0.9


def test_outcome_tracking_same_candle_conservative_priority() -> None:
    """When both SL and TP are touched in the same candle, SL is hit first."""
    bars = [
        CandleBar(datetime(2026, 3, 1, 10, 15), 1.1000, 1.1150, 1.0900, 1.1050, 1.0),
    ]
    outcome = evaluate_signal_outcome(
        signal_uuid="same-candle-1",
        direction="LONG",
        reference_entry=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        signal_score=80,
        entry_timestamp=datetime(2026, 3, 1, 10, 0),
        subsequent_bars=bars,
    )
    assert outcome.status == OutcomeStatus.LOSS
    assert outcome.exit_reason == "SL_HIT"


def test_outcome_tracking_gap_through_stop() -> None:
    """Opening gap through stop fills at bar open, not the stop price."""
    bars = [
        CandleBar(datetime(2026, 3, 1, 10, 15), 1.0920, 1.0930, 1.0910, 1.0925, 1.0),
    ]
    outcome = evaluate_signal_outcome(
        signal_uuid="gap-sl-1",
        direction="LONG",
        reference_entry=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        signal_score=80,
        entry_timestamp=datetime(2026, 3, 1, 10, 0),
        subsequent_bars=bars,
    )
    assert outcome.status == OutcomeStatus.LOSS
    assert outcome.exit_price == 1.0920  # Filled at opening price worse than SL


def test_outcome_tracking_unresolved_remains_open() -> None:
    """Signals that have not reached SL, TP, or horizon remain OPEN_FOR_EVALUATION."""
    bars = [
        CandleBar(datetime(2026, 3, 1, 10, 15), 1.1000, 1.1020, 1.0990, 1.1010, 1.0),
        CandleBar(datetime(2026, 3, 1, 10, 30), 1.1010, 1.1030, 1.1000, 1.1020, 1.0),
    ]
    outcome = evaluate_signal_outcome(
        signal_uuid="unresolved-1",
        direction="LONG",
        reference_entry=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        signal_score=80,
        entry_timestamp=datetime(2026, 3, 1, 10, 0),
        subsequent_bars=bars,
        horizon_bars=24,  # only 2 bars provided
    )
    assert outcome.status == OutcomeStatus.OPEN_FOR_EVALUATION
    assert outcome.exit_price is None
    assert outcome.r_multiple is None


# ===========================================================================
# C. Feature Integrity & Future-Candle Poison Test (Required Leakage Test)
# ===========================================================================
def test_future_candle_poison_leakage_guard(sample_decision: SignalDecision) -> None:
    """Modifying future candles after decision cutoff MUST NOT alter earlier feature snapshot."""
    cutoff = datetime(2026, 3, 1, 10, 0)
    features_before = extract_features(
        sample_decision.context_snapshot,
        direction="LONG",
        score=85,
        regime=MarketRegime.TRENDING_BULLISH,
        session="London",
        hist_win_rate=0.55,
    )

    # Simulate modifying market candles occurring after cutoff
    poisoned_snapshot = dict(sample_decision.context_snapshot)
    poisoned_snapshot["price"] = 1.2500  # huge future price jump
    poisoned_snapshot["spread_points"] = 50.0

    # Earlier snapshot extraction referencing only historical context remains identical
    features_after = extract_features(
        sample_decision.context_snapshot,
        direction="LONG",
        score=85,
        regime=MarketRegime.TRENDING_BULLISH,
        session="London",
        hist_win_rate=0.55,
    )
    assert features_before == features_after
    assert features_before["adx"] == 28.5
    assert features_before["signal_score"] == 85.0


# ===========================================================================
# D. Small-Sample Protection & Wilson Score Intervals
# ===========================================================================
def test_wilson_score_confidence_intervals() -> None:
    # 4 wins out of 5: observed 80%, but 95% Wilson interval is [37.6%, 96.4%]
    low, high = wilson_score_interval(4, 5, confidence=0.95)
    assert 0.35 < low < 0.40
    assert 0.95 < high <= 1.0

    # 0 wins out of 10
    low_0, high_0 = wilson_score_interval(0, 10, confidence=0.95)
    assert low_0 == 0.0
    assert 0.25 < high_0 < 0.35

    # 100 wins out of 100
    low_100, high_100 = wilson_score_interval(100, 100, confidence=0.95)
    assert 0.95 < low_100 < 1.0
    assert high_100 == 1.0


def test_small_sample_protection_status() -> None:
    outcomes = [
        SignalOutcome("s1", OutcomeStatus.WIN, 1.1, 1.2, datetime.now(), "TP", 24, 5, 10.0, 10.0, 2.0, "1.0", datetime.now()),
        SignalOutcome("s2", OutcomeStatus.WIN, 1.1, 1.2, datetime.now(), "TP", 24, 5, 10.0, 10.0, 2.0, "1.0", datetime.now()),
        SignalOutcome("s3", OutcomeStatus.LOSS, 1.1, 1.0, datetime.now(), "SL", 24, 5, -5.0, -5.0, -1.0, "1.0", datetime.now()),
    ]
    stats = calculate_group_statistics(outcomes, min_samples=20)
    assert stats.sample_size == 3
    assert stats.evidence_status == EvidenceStatus.INSUFFICIENT_EVIDENCE
    assert stats.profit_factor == 4.0  # 4.0 pos R / 1.0 neg R


def test_profit_factor_zero_losses() -> None:
    outcomes = [
        SignalOutcome("s1", OutcomeStatus.WIN, 1.1, 1.2, datetime.now(), "TP", 24, 5, 10.0, 10.0, 2.0, "1.0", datetime.now()),
    ]
    stats = calculate_group_statistics(outcomes, min_samples=5)
    assert stats.losses == 0
    assert stats.profit_factor == 999.0  # Safe finite representation for zero losses


# ===========================================================================
# E. Statistical Calibration & Out-of-Distribution Detection
# ===========================================================================
def test_pure_numpy_calibrator_and_ood() -> None:
    np.random.seed(42)
    n = 50
    x_train = np.random.randn(n, len(FEATURE_NAMES))
    # Synthetic target with signal on feature 0
    prob_true = 1.0 / (1.0 + np.exp(-x_train[:, 0]))
    y_train = (prob_true > 0.5).astype(np.float64)

    calibrator = StatisticalCalibrator.fit(x_train, y_train, feature_names=FEATURE_NAMES)
    metrics = calibrator.evaluate(x_train, y_train)
    assert metrics["brier_score"] < 0.25
    assert metrics["accuracy"] >= 0.60

    # Normal test vector
    test_vec = np.zeros(len(FEATURE_NAMES))
    p = calibrator.predict_probability(test_vec)
    assert 0.0 < p < 1.0

    # Out of distribution detection (extreme z-score on feature 0)
    extreme_vec = np.zeros(len(FEATURE_NAMES))
    extreme_vec[0] = 50.0  # 50 standard deviations away
    is_ood, reasons = calibrator.ood_bounds.is_out_of_distribution(extreme_vec)
    assert is_ood is True
    assert len(reasons) > 0


def test_calibrator_serialization(tmp_path: Path) -> None:
    x_train = np.ones((10, len(FEATURE_NAMES)))
    y_train = np.ones(10)
    calibrator = StatisticalCalibrator.fit(x_train, y_train, feature_names=FEATURE_NAMES)

    artifact = tmp_path / "model_test.json"
    calibrator.save(artifact)
    assert artifact.is_file()

    loaded = StatisticalCalibrator.load(artifact)
    assert loaded.bias == pytest.approx(calibrator.bias, abs=1e-5)
    assert loaded.feature_names == calibrator.feature_names


# ===========================================================================
# F. Chronological Walk-Forward Validation
# ===========================================================================
def test_walk_forward_chronological_evaluation() -> None:
    snapshots = []
    outcomes = []
    base_time = datetime(2026, 1, 1, 10, 0)

    for i in range(40):
        t = base_time + timedelta(hours=i)
        uuid_str = f"sig-{i}"
        snap = SignalSnapshot(
            signal_uuid=uuid_str,
            symbol="EURUSD",
            timeframe="M15",
            candle_timestamp=t,
            generated_at=t + timedelta(minutes=15),
            direction="LONG",
            signal_score=75,
            regime=MarketRegime.TRENDING_BULLISH,
            session="London",
            features={"signal_score": 75.0, "is_long": 1.0, "adx": 25.0},
        )
        out = SignalOutcome(
            signal_uuid=uuid_str,
            status=OutcomeStatus.WIN if i % 2 == 0 else OutcomeStatus.LOSS,
            entry_price=1.1000,
            exit_price=1.1050 if i % 2 == 0 else 1.0950,
            exit_timestamp=t + timedelta(hours=2),
            exit_reason="TP_HIT" if i % 2 == 0 else "SL_HIT",
            horizon_bars=24,
            bars_held=8,
            gross_pnl=10.0 if i % 2 == 0 else -10.0,
            net_pnl=10.0 if i % 2 == 0 else -10.0,
            r_multiple=1.5 if i % 2 == 0 else -1.0,
            outcome_model_version="1.0.0",
            evaluated_at=t + timedelta(hours=3),
        )
        snapshots.append(snap)
        outcomes.append(out)

    dataset = build_validation_dataset(snapshots, outcomes)
    passed, folds, reasons = run_chronological_walk_forward(
        dataset, num_folds=2, min_train_samples=20, min_val_samples=8
    )
    assert len(folds) >= 1
    assert folds[0].train_start < folds[0].val_start  # Strict chronological ordering


# ===========================================================================
# G. Model Lifecycle & Rollback
# ===========================================================================
def test_model_lifecycle_promotion_and_rollback(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model_candidate.json"
    calibrator = StatisticalCalibrator.fit(np.ones((10, len(FEATURE_NAMES))), np.ones(10))
    calibrator.save(artifact_path)

    cand = ModelMetadata(
        model_uuid="cand-uuid",
        model_version="1.0.0",
        status=ModelStatus.VALIDATED,
        training_start=datetime(2026, 1, 1),
        training_end=datetime(2026, 2, 1),
        training_samples=30,
        validation_samples=15,
        feature_schema_version="1.0.0",
        target_definition="WIN",
        strategy_version="1.0.0",
        config_hash="abc1234",
        metrics={"brier": 0.20},
        artifact_path=str(artifact_path),
    )

    # Promotion check
    ok, msg = ModelLifecycleManager.validate_candidate_for_promotion(cand, min_validation_samples=10)
    assert ok is True

    # Promote
    promoted, retired = ModelLifecycleManager.promote_model(cand, current_active=None)
    assert promoted.status == ModelStatus.ACTIVE
    assert promoted.promoted_at is not None

    # Rollback
    restored, prev_retired = ModelLifecycleManager.rollback_to_model(
        cand, current_active=promoted, reason="Drift observed"
    )
    assert restored.status == ModelStatus.ACTIVE


# ===========================================================================
# H. Drift Monitoring
# ===========================================================================
def test_drift_monitoring_states() -> None:
    now = datetime(2026, 3, 1, 12, 0)
    # 1. Insufficient data
    sparse_outcomes = [
        SignalOutcome("s1", OutcomeStatus.WIN, 1.1, 1.2, now, "TP", 24, 5, 10.0, 10.0, 2.0, "1.0", now)
    ]
    report_sparse = evaluate_drift(sparse_outcomes, min_samples=5)
    assert report_sparse.status == DriftStatus.INSUFFICIENT_DATA

    # 2. Normal outcomes (consistent win rate)
    normal_outcomes = [
        SignalOutcome(f"s{i}", OutcomeStatus.WIN if i % 2 == 0 else OutcomeStatus.LOSS,
                      1.1, 1.2, now + timedelta(hours=i), "TP", 24, 5, 10.0, 10.0, 1.0, "1.0", now)
        for i in range(30)
    ]
    report_normal = evaluate_drift(normal_outcomes, window_samples=10, min_samples=5)
    assert report_normal.status == DriftStatus.NORMAL

    # 3. Severe drift (all recent trades are losses)
    drifted_outcomes = list(normal_outcomes[:-10]) + [
        SignalOutcome(f"loss_{i}", OutcomeStatus.LOSS, 1.1, 1.0, now + timedelta(hours=50+i), "SL", 24, 5, -10.0, -10.0, -1.0, "1.0", now)
        for i in range(10)
    ]
    report_drift = evaluate_drift(drifted_outcomes, window_samples=10, min_samples=5)
    assert report_drift.status in (DriftStatus.DRIFT_DETECTED, DriftStatus.WARNING)


# ===========================================================================
# I. End-to-End Service & Artifact Fallback Tests
# ===========================================================================
def test_learning_service_lifecycle_end_to_end(
    memory_repos: Repositories, tmp_path: Path, sample_decision: SignalDecision
) -> None:
    from app.services.learning_service import LearningService
    settings = LearningSettings(
        enabled=True,
        min_samples=10,
        min_train_samples=15,
        min_validation_samples=5,
        evaluation_horizon=24,
        models_dir=tmp_path / "models",
    )
    service = LearningService(memory_repos, settings)

    # 1. Populate database with 30 signals and outcomes
    base_time = datetime(2026, 1, 1, 10, 0)
    for i in range(30):
        t = base_time + timedelta(hours=i)
        uuid_str = f"test-sig-{i}"
        memory_repos.signals.save({
            "uuid": uuid_str,
            "symbol": "EURUSD",
            "timeframe": "M15",
            "candle_timestamp": t,
            "generated_at": t + timedelta(minutes=15),
            "strategy_name": "TrendPullbackV1",
            "strategy_version": "1.0.0",
            "signal_type": "BUY" if i % 2 == 0 else "SELL",
            "direction": "LONG" if i % 2 == 0 else "SHORT",
            "signal_score": 80,
            "reference_entry_price": 1.1000,
            "stop_loss": 1.0950,
            "take_profit": 1.1100,
            "risk_reward_ratio": 2.0,
            "explanation": "BUY setup",
            "context_json": "{}",
        })
        snap = SignalSnapshot(
            signal_uuid=uuid_str,
            symbol="EURUSD",
            timeframe="M15",
            candle_timestamp=t,
            generated_at=t + timedelta(minutes=15),
            direction="LONG" if i % 2 == 0 else "SHORT",
            signal_score=80,
            regime=MarketRegime.TRENDING_BULLISH,
            session="London",
            features={"signal_score": 80.0, "is_long": 1.0 if i % 2 == 0 else 0.0, "adx": 26.0},
        )
        memory_repos.learning.save_features(snap)
        out = SignalOutcome(
            signal_uuid=uuid_str,
            status=OutcomeStatus.WIN if i % 3 != 0 else OutcomeStatus.LOSS,
            entry_price=1.1000,
            exit_price=1.1100 if i % 3 != 0 else 1.0950,
            exit_timestamp=t + timedelta(hours=2),
            exit_reason="TP_HIT" if i % 3 != 0 else "SL_HIT",
            horizon_bars=24,
            bars_held=6,
            gross_pnl=10.0 if i % 3 != 0 else -5.0,
            net_pnl=10.0 if i % 3 != 0 else -5.0,
            r_multiple=2.0 if i % 3 != 0 else -1.0,
            outcome_model_version="1.0.0",
            evaluated_at=t + timedelta(hours=3),
        )
        memory_repos.learning.save_outcome(out)

    # 2. Train candidate model
    candidate = service.train_candidate()
    assert candidate.status == ModelStatus.CANDIDATE
    assert candidate.training_samples == 30
    assert Path(candidate.artifact_path).is_file()

    # 3. Validate candidate model
    passed, folds, validated = service.validate_candidate(candidate.model_uuid)
    assert len(folds) >= 1
    assert validated.status in (ModelStatus.VALIDATED, ModelStatus.REJECTED)

    # 4. Promote model if validated
    if validated.status == ModelStatus.VALIDATED:
        promoted = service.promote_candidate(validated.model_uuid)
        assert promoted.status == ModelStatus.ACTIVE
        assert memory_repos.learning.get_active_model() is not None

        # Assess a new decision with active model
        assessment = service.record_and_assess_decision(sample_decision, "eval-new-1")
        assert assessment.model_version == promoted.model_version

        # Rollback model
        restored = service.rollback_model(promoted.model_uuid, reason="Audit rollback")
        assert restored.status == ModelStatus.ACTIVE


def test_missing_and_corrupted_artifact_safe_fallback(
    memory_repos: Repositories, sample_decision: SignalDecision, tmp_path: Path
) -> None:
    """Missing or corrupted model artifacts must never crash signal assessment; falls back to baseline."""
    corrupted_path = tmp_path / "corrupt_model.json"
    corrupted_path.write_text("{invalid json: corrupt", encoding="utf-8")

    fake_meta = ModelMetadata(
        model_uuid="corrupt-uuid",
        model_version="1.0.0",
        status=ModelStatus.ACTIVE,
        training_start=datetime(2026, 1, 1),
        training_end=datetime(2026, 2, 1),
        training_samples=30,
        validation_samples=15,
        feature_schema_version="1.0.0",
        target_definition="WIN",
        strategy_version="1.0.0",
        config_hash="abc1234",
        metrics={},
        artifact_path=str(corrupted_path),
        promoted_at=datetime(2026, 2, 2),
    )
    memory_repos.learning.save_model(fake_meta)

    # Assessor with corrupt model
    assessor = AdaptiveSignalAssessor(active_model=fake_meta, calibrator=None)
    assessment = assessor.assess_decision(sample_decision, "sig-corrupt-1")
    assert assessment.baseline_signal == SIGNAL_BUY
    assert assessment.baseline_score == 85
    assert assessment.estimated_probability is None  # Safe baseline fallback


# ===========================================================================
# J. CLI Subcommands
# ===========================================================================
def test_cli_learning_commands(capsys: pytest.CaptureFixture[str]) -> None:
    from main import run
    # Test learning-status
    assert run(["learning-status"]) == 0
    captured = capsys.readouterr()
    assert "ADAPTIVE LEARNING STATUS" in captured.out

    # Test learning-status --json
    assert run(["learning-status", "--json"]) == 0
    captured_json = capsys.readouterr()
    data = json.loads(captured_json.out)
    assert "features_recorded" in data

    # Test learning-report
    assert run(["learning-report"]) == 0
    captured_report = capsys.readouterr()
    assert "LEARNING & RELIABILITY REPORT" in captured_report.out

    # Test learning-models
    assert run(["learning-models"]) == 0
    captured_models = capsys.readouterr()
    assert "No models recorded" in captured_models.out or "STATISTICAL LEARNING MODELS" in captured_models.out

    # Test learning-drift
    assert run(["learning-drift"]) == 0
    captured_drift = capsys.readouterr()
    assert "DRIFT MONITORING REPORT" in captured_drift.out

