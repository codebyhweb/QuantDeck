"""Point-in-time feature extraction for Phase 4 adaptive learning.

Guarantees:
- Pure point-in-time extraction strictly using closed-bar metrics at decision time.
- No future-candle leakage.
- Deterministic numeric encoding with documented schemas.
- Explicit handling and imputation of missing values.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from app.backtest.metrics import (
    SESSION_ASIAN,
    SESSION_LONDON,
    SESSION_NEW_YORK,
    session_of,
)
from app.learning.models import (
    MarketRegime,
    ReliabilityStats,
    SignalSnapshot,
)
from app.learning.regime import classify_from_context_snapshot, classify_regime
from app.signals.models import (
    DIRECTION_LONG,
    DIRECTION_SHORT,
    SIGNAL_BUY,
    SIGNAL_SELL,
    SignalDecision,
)

FEATURE_SCHEMA_VERSION = "1.0.0"

#: Standard ordered feature names for vectorization and model input
FEATURE_NAMES: tuple[str, ...] = (
    "signal_score",
    "is_long",
    "risk_reward",
    "stop_distance_atr",
    "adx",
    "atr_percent",
    "rsi",
    "macd_bullish",
    "ema_alignment",
    "htf_trend_alignment",
    "structure_aligned",
    "room_r",
    "spread_atr_ratio",
    "session_asian",
    "session_london",
    "session_new_york",
    "regime_trending",
    "regime_ranging",
    "regime_high_vol",
    "regime_low_vol",
    "hist_win_rate",
)

#: Default fallback values for missing features
FEATURE_DEFAULTS: Mapping[str, float] = {
    "signal_score": 50.0,
    "is_long": 1.0,
    "risk_reward": 1.5,
    "stop_distance_atr": 1.5,
    "adx": 20.0,
    "atr_percent": 0.07,
    "rsi": 50.0,
    "macd_bullish": 0.5,
    "ema_alignment": 0.0,
    "htf_trend_alignment": 0.0,
    "structure_aligned": 0.0,
    "room_r": 1.5,
    "spread_atr_ratio": 0.05,
    "session_asian": 0.0,
    "session_london": 1.0,
    "session_new_york": 0.0,
    "regime_trending": 0.0,
    "regime_ranging": 1.0,
    "regime_high_vol": 0.0,
    "regime_low_vol": 0.0,
    "hist_win_rate": 0.5,
}


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Safely convert value to finite float."""
    if val is None:
        return default
    try:
        f = float(val)
        return default if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return default


def extract_features(
    snapshot: Mapping[str, Any],
    *,
    direction: str,
    score: int,
    regime: MarketRegime,
    session: str,
    hist_win_rate: float = 0.5,
) -> dict[str, float]:
    """Extract numeric feature dictionary from a decision snapshot.

    All metrics are derived strictly from point-in-time indicators present
    in the snapshot.
    """
    is_long = 1.0 if direction == DIRECTION_LONG else 0.0

    # Extract timeframe snapshot for signal timeframe
    timeframes = snapshot.get("timeframes") or {}
    signal_tf = snapshot.get("signal_timeframe") or ""
    tf_data = timeframes.get(signal_tf) or {}

    trend = tf_data.get("trend") or {}
    momentum = tf_data.get("momentum") or {}
    volatility = tf_data.get("volatility") or {}
    structure = tf_data.get("structure") or {}
    levels = tf_data.get("levels") or {}

    evaluated = snapshot.get("evaluated") or {}
    plan = evaluated.get("plan") or {}

    # Risk and plan metrics
    rr = _safe_float(plan.get("risk_reward"), default=1.5)
    stop_atr = _safe_float(plan.get("stop_distance_atr"), default=1.5)
    room_r = _safe_float(plan.get("room_r"), default=2.0)

    # Momentum metrics
    adx = _safe_float(momentum.get("adx"), default=20.0)
    rsi = _safe_float(momentum.get("rsi"), default=50.0)
    macd_bull = 1.0 if momentum.get("macd_bullish") else 0.0

    # Volatility metrics
    atr_pct = _safe_float(volatility.get("atr_percent"), default=0.07)
    point = _safe_float(snapshot.get("point"), default=0.0001)
    spread_points = _safe_float(snapshot.get("spread_points"), default=0.0)
    atr = _safe_float(plan.get("atr"), default=0.0)
    spread_atr = (spread_points * point / atr) if atr > 0 else 0.05

    # Trend and EMA alignment
    ema_aligned = 0.0
    trend_dir = trend.get("direction")
    if is_long == 1.0 and trend_dir == "bullish":
        ema_aligned = 1.0
    elif is_long == 0.0 and trend_dir == "bearish":
        ema_aligned = 1.0

    # Higher timeframe alignment (look for context timeframes)
    htf_aligned = 0.0
    context_tfs = snapshot.get("context_timeframes") or []
    if context_tfs:
        htf_matches = 0
        htf_count = 0
        for ctf in context_tfs:
            if ctf == signal_tf:
                continue
            ctf_data = timeframes.get(ctf) or {}
            ctf_trend = (ctf_data.get("trend") or {}).get("direction")
            if ctf_trend:
                htf_count += 1
                if is_long == 1.0 and ctf_trend == "bullish":
                    htf_matches += 1
                elif is_long == 0.0 and ctf_trend == "bearish":
                    htf_matches += 1
        if htf_count > 0:
            htf_aligned = htf_matches / htf_count

    # Market structure alignment
    struct_label = structure.get("label")
    struct_aligned = 0.0
    if is_long == 1.0 and struct_label == "bullish":
        struct_aligned = 1.0
    elif is_long == 0.0 and struct_label == "bearish":
        struct_aligned = 1.0

    # Session one-hot
    sess_asian = 1.0 if session == SESSION_ASIAN else 0.0
    sess_london = 1.0 if session == SESSION_LONDON else 0.0
    sess_ny = 1.0 if session == SESSION_NEW_YORK else 0.0

    # Regime one-hot
    reg_trending = 1.0 if regime in (MarketRegime.TRENDING_BULLISH, MarketRegime.TRENDING_BEARISH) else 0.0
    reg_ranging = 1.0 if regime == MarketRegime.RANGING else 0.0
    reg_high_vol = 1.0 if regime == MarketRegime.HIGH_VOLATILITY else 0.0
    reg_low_vol = 1.0 if regime == MarketRegime.LOW_VOLATILITY else 0.0

    return {
        "signal_score": float(score),
        "is_long": is_long,
        "risk_reward": rr,
        "stop_distance_atr": stop_atr,
        "adx": adx,
        "atr_percent": atr_pct,
        "rsi": rsi,
        "macd_bullish": macd_bull,
        "ema_alignment": ema_aligned,
        "htf_trend_alignment": htf_aligned,
        "structure_aligned": struct_aligned,
        "room_r": room_r,
        "spread_atr_ratio": spread_atr,
        "session_asian": sess_asian,
        "session_london": sess_london,
        "session_new_york": sess_ny,
        "regime_trending": reg_trending,
        "regime_ranging": reg_ranging,
        "regime_high_vol": reg_high_vol,
        "regime_low_vol": reg_low_vol,
        "hist_win_rate": float(hist_win_rate),
    }


def extract_from_decision(
    decision: SignalDecision,
    signal_uuid: str,
    historical_stats: ReliabilityStats | None = None,
) -> SignalSnapshot:
    """Create an immutable SignalSnapshot from a live SignalDecision."""
    direction = decision.direction or (
        DIRECTION_LONG if decision.signal_type == SIGNAL_BUY else DIRECTION_SHORT
    )
    session = session_of(decision.candle_timestamp)
    regime = classify_from_context_snapshot(decision.context_snapshot)

    hist_win_rate = (
        historical_stats.win_rate
        if historical_stats and historical_stats.win_rate is not None
        else 0.5
    )

    features = extract_features(
        decision.context_snapshot,
        direction=direction,
        score=decision.score,
        regime=regime,
        session=session,
        hist_win_rate=hist_win_rate,
    )

    return SignalSnapshot(
        signal_uuid=signal_uuid,
        symbol=decision.symbol,
        timeframe=decision.timeframe,
        candle_timestamp=decision.candle_timestamp,
        generated_at=decision.generated_at,
        direction=direction,
        signal_score=decision.score,
        regime=regime,
        session=session,
        features=features,
    )


def features_to_vector(
    features: Mapping[str, float],
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> np.ndarray:
    """Convert a feature mapping to an ordered 1D numpy array."""
    vec = np.zeros(len(feature_names), dtype=np.float64)
    for i, name in enumerate(feature_names):
        default = FEATURE_DEFAULTS.get(name, 0.0)
        vec[i] = _safe_float(features.get(name), default=default)
    return vec


def serialize_features(features: Mapping[str, float]) -> str:
    """Serialize features deterministically to JSON."""
    return json.dumps(
        {k: round(v, 6) for k, v in sorted(features.items())},
        separators=(",", ":"),
    )


def deserialize_features(raw_json: str) -> dict[str, float]:
    """Deserialize features from JSON string."""
    data = json.loads(raw_json)
    return {k: float(v) for k, v in data.items()}
