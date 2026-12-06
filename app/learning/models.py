"""Core domain models, enums and value types for Phase 4 adaptive learning.

This module defines:
- Signal lifecycle outcome statuses.
- Point-in-time market regimes.
- Model lifecycle states.
- Evidence and calibration statuses.
- Drift statuses.
- Immutable feature snapshot representations.
- Value objects for reliability statistics, validation folds, and assessments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Mapping, Sequence

from app.timeutils import utc_now


class OutcomeStatus(str, Enum):
    """Signal outcome evaluation lifecycle states."""

    PENDING = "PENDING"
    OPEN_FOR_EVALUATION = "OPEN_FOR_EVALUATION"
    WIN = "WIN"
    LOSS = "LOSS"
    BREAK_EVEN = "BREAK_EVEN"
    EXPIRED = "EXPIRED"
    INVALID_DATA = "INVALID_DATA"


class MarketRegime(str, Enum):
    """Point-in-time market regime classification."""

    TRENDING_BULLISH = "TRENDING_BULLISH"
    TRENDING_BEARISH = "TRENDING_BEARISH"
    RANGING = "RANGING"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    LOW_VOLATILITY = "LOW_VOLATILITY"
    UNKNOWN = "UNKNOWN"


class ModelStatus(str, Enum):
    """Lifecycle states for statistical learning models."""

    CANDIDATE = "CANDIDATE"
    VALIDATED = "VALIDATED"
    ACTIVE = "ACTIVE"
    REJECTED = "REJECTED"
    RETIRED = "RETIRED"


class EvidenceStatus(str, Enum):
    """Evidence qualification for learned signal assessments."""

    SUFFICIENT_EVIDENCE = "SUFFICIENT_EVIDENCE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    OUT_OF_DISTRIBUTION = "OUT_OF_DISTRIBUTION"
    DATA_QUALITY_WARNING = "DATA_QUALITY_WARNING"


class DriftStatus(str, Enum):
    """Drift assessment status."""

    NORMAL = "NORMAL"
    WARNING = "WARNING"
    DRIFT_DETECTED = "DRIFT_DETECTED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


def wilson_score_interval(
    successes: int, total: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Calculate the Wilson score confidence interval for a binomial proportion.

    Guarantees mathematically rigorous, asymmetric confidence intervals for small
    and extreme proportions, preventing misleading overconfidence.
    """
    if total <= 0:
        return 0.0, 0.0
    if successes < 0 or successes > total:
        raise ValueError(f"Successes ({successes}) must be between 0 and total ({total})")

    # z = 1.95996 for 95% confidence
    z = 1.959963984540054 if abs(confidence - 0.95) < 1e-4 else 1.96
    p_hat = successes / total
    denom = 1.0 + (z**2) / total
    center = (p_hat + (z**2) / (2.0 * total)) / denom
    spread = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) / total) + (z**2) / (4.0 * total**2))

    lower = max(0.0, center - spread)
    upper = min(1.0, center + spread)
    return lower, upper


@dataclass(frozen=True, slots=True)
class SignalSnapshot:
    """Immutable point-in-time snapshot of signal characteristics at decision time."""

    signal_uuid: str
    symbol: str
    timeframe: str
    candle_timestamp: datetime
    generated_at: datetime
    direction: str
    signal_score: int
    regime: MarketRegime
    session: str
    features: Mapping[str, float]
    model_version: str | None = None


@dataclass(frozen=True, slots=True)
class SignalOutcome:
    """Evaluated subsequent market outcome for a historical signal."""

    signal_uuid: str
    status: OutcomeStatus
    entry_price: float | None
    exit_price: float | None
    exit_timestamp: datetime | None
    exit_reason: str | None
    horizon_bars: int
    bars_held: int | None
    gross_pnl: float | None
    net_pnl: float | None
    r_multiple: float | None
    outcome_model_version: str
    evaluated_at: datetime


@dataclass(frozen=True, slots=True)
class ReliabilityStats:
    """Point-in-time historical performance statistics for a group of signals."""

    group_label: str
    sample_size: int
    wins: int
    losses: int
    break_evens: int
    win_rate: float | None
    ci_lower: float | None
    ci_upper: float | None
    average_r: float | None
    median_r: float | None
    expectancy: float | None
    profit_factor: float | None
    longest_losing_streak: int
    evidence_status: EvidenceStatus


@dataclass(frozen=True, slots=True)
class LearnedAssessment:
    """Evidence-based statistical assessment accompanying the baseline signal.

    IMPORTANT: Does NOT rewrite the baseline Phase 2 signal or score. It wraps
    the signal with an empirical evaluation of historical reliability.
    """

    signal_uuid: str
    symbol: str
    timeframe: str
    baseline_signal: str
    baseline_score: int
    baseline_direction: str | None
    regime: MarketRegime
    evidence_status: EvidenceStatus
    estimated_probability: float | None
    ci_lower: float | None
    ci_upper: float | None
    sample_size: int
    model_version: str | None
    reliability_notes: tuple[str, ...]
    out_of_distribution: bool = False
    disclaimer: str = (
        "Historical success rates and statistical estimates do not guarantee "
        "future trading performance."
    )


@dataclass(frozen=True, slots=True)
class ValidationFoldResult:
    """Outcomes from a single chronological validation fold."""

    fold_index: int
    train_start: datetime
    train_end: datetime
    val_start: datetime
    val_end: datetime
    train_samples: int
    val_samples: int
    brier_score: float
    baseline_brier_score: float
    log_loss: float
    accuracy: float
    win_rate: float | None
    expectancy_r: float | None
    passed: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    """Comprehensive provenance and acceptance audit record for a learning model."""

    model_uuid: str
    model_version: str
    status: ModelStatus
    training_start: datetime
    training_end: datetime
    training_samples: int
    validation_samples: int
    feature_schema_version: str
    target_definition: str
    strategy_version: str
    config_hash: str
    metrics: Mapping[str, Any]
    artifact_path: str
    rejection_reason: str | None = None
    promoted_at: datetime | None = None
    retired_at: datetime | None = None
    created_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True, slots=True)
class DriftReport:
    """Summary of model performance and feature drift monitoring."""

    report_uuid: str
    status: DriftStatus
    window_samples: int
    reference_samples: int
    recent_win_rate: float | None
    reference_win_rate: float | None
    win_rate_delta: float | None
    recent_expectancy: float | None
    reference_expectancy: float | None
    expectancy_delta: float | None
    metrics: Mapping[str, Any]
    summary: str
    created_at: datetime
