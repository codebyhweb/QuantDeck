"""Deterministic 0-100 signal scoring.

Phase-2 requirements 22, 30 and 41.

Rules this module obeys
-----------------------
**Deterministic.** Every component is a pure function of the supplied context,
settings and plan. No randomness, no clock, no iteration over unordered data.
Same input, same score (requirement 47).

**Explainable.** Every component returns the numbers that produced it, and those
strings become the signal's explanation (requirement 30). Nothing is templated
prose.

**Not a probability.** ``score = 84`` means "84 of the 100 available points for
this rule set were earned". It is not an 84% chance of anything.

**Missing data is not a zero.** A component whose inputs are unavailable scores
``0.0`` *and* says so. The distinction between "measured and poor" and "not
measured" is preserved in the explanation.
"""

from __future__ import annotations

from app.analysis.context import MarketContext, TimeframeAnalysis
from app.analysis.indicators import IndicatorSnapshot
from app.analysis.momentum import MomentumAnalysis
from app.analysis.structure import BOS_BULLISH, MarketStructure
from app.analysis.volatility import (
    VOLATILITY_HIGH,
    VOLATILITY_LOW,
    VOLATILITY_NORMAL,
    VolatilityAnalysis,
)
from app.signals.models import (
    DIRECTION_LONG,
    RiskPlan,
    ScoreBreakdown,
    ScoreComponent,
)
from app.signals.settings import (
    BEARISH_TRENDS,
    BULLISH_TRENDS,
    TREND_NEUTRAL,
    TREND_STRONG_BEARISH,
    TREND_STRONG_BULLISH,
    StrategySettings,
)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _linear(value: float, start: float, end: float) -> float:
    """Map *value* onto 0-1 across ``[start, end]``, clamped at both ends."""
    if end == start:
        return 0.0
    return _clamp((value - start) / (end - start))


# ---------------------------------------------------------------------------
# Component: higher-timeframe alignment
# ---------------------------------------------------------------------------
def alignment_fraction(label: str | None, direction: str) -> tuple[float, str]:
    """Grade how well one timeframe's trend agrees with *direction*.

    A strongly aligned trend earns full points and a merely aligned one earns
    60%: the difference between ``EMA20 > EMA50 > EMA200`` and ``EMA20 > EMA50``
    is the difference between a confirmed and a tentative trend, and the score is
    the right place to express that. A trend pointing the other way earns 0.
    """
    if label is None:
        return 0.0, "trend not determinable from available history"

    wanted_strong = TREND_STRONG_BULLISH if direction == DIRECTION_LONG else TREND_STRONG_BEARISH
    wanted_plain = BULLISH_TRENDS if direction == DIRECTION_LONG else BEARISH_TRENDS

    if label == wanted_strong:
        return 1.0, f"{label} aligns fully with the {direction.lower()} side"
    if label in wanted_plain:
        return 0.6, f"{label} aligns, but the EMAs are not fully stacked"
    if label == TREND_NEUTRAL:
        return 0.0, "neutral trend - no alignment to trade with"
    return 0.0, f"{label} opposes a {direction.lower()} trade"


# ---------------------------------------------------------------------------
# Component: entry-timeframe trend
# ---------------------------------------------------------------------------
def entry_trend_fraction(entry: TimeframeAnalysis, direction: str) -> tuple[float, str]:
    """Grade the entry timeframe's own EMA structure."""
    trend = entry.trend
    if not trend.available:
        return 0.0, f"{entry.timeframe} trend unavailable ({trend.reason})"

    aligned = (trend.label in BULLISH_TRENDS) if direction == DIRECTION_LONG else (
        trend.label in BEARISH_TRENDS
    )
    strongly = trend.strongly_bullish if direction == DIRECTION_LONG else trend.strongly_bearish

    stack = entry.snapshot.ema_stack
    side = "above" if trend.price_above_slow else "below"
    detail = f"{entry.timeframe} EMA stack {stack}, price {side} EMA_slow"

    if strongly:
        return 1.0, detail
    if aligned:
        return 0.7, detail
    if trend.neutral:
        return 0.35, detail + " (neutral)"
    return 0.0, detail + " (opposes the trade)"


# ---------------------------------------------------------------------------
# Component: pullback quality
# ---------------------------------------------------------------------------
def pullback_fraction(
    snapshot: IndicatorSnapshot, direction: str, settings: StrategySettings
) -> tuple[float, str]:
    """Grade how well price has retraced toward EMA_fast.

    The ladder is expressed in ATR units so it means the same thing on every
    instrument, and it rewards a wick *into* the average that closes back on the
    trend side - the textbook pullback entry - above merely being near it.

    The thresholds are not guesses. Measuring ``(close - EMA20) / ATR`` over
    ~12,000 in-uptrend M15 bars of real EURUSD, GBPUSD, USDJPY and XAUUSD data
    gives a median of +0.5 ATR, a mean absolute distance of 1.0 ATR, a 75th
    percentile of +1.3 and a 95th percentile of +2.5. A bar whose low actually
    reaches EMA20 and closes above it occurs on about 16% of uptrend bars - so
    that, and not mere proximity, is the genuine pullback. The rungs below follow
    those numbers directly.

    Extension is penalised rather than forbidden: entering 3 ATR above EMA20 is
    chasing, so it earns nothing, but the direction may still be valid and the
    higher-timeframe components can carry the score.
    """
    ema_fast = snapshot.ema_fast
    ema_slow = snapshot.ema_slow
    atr = snapshot.atr
    if ema_fast is None or ema_slow is None or atr is None or atr <= 0:
        return 0.0, "pullback cannot be measured (EMA or ATR unavailable)"

    if direction == DIRECTION_LONG:
        distance = (snapshot.close - ema_fast) / atr
        touched = snapshot.low <= ema_fast
        still_on_trend_side = snapshot.close > ema_slow
        side = "above"
    else:
        distance = (ema_fast - snapshot.close) / atr
        touched = snapshot.high >= ema_fast
        still_on_trend_side = snapshot.close < ema_slow
        side = "below"

    if distance < 0:
        if still_on_trend_side:
            return 0.5, (
                f"price closed {abs(distance):.2f} ATR beyond EMA_fast but is still on the "
                f"trend side of EMA_slow - a deeper retracement"
            )
        return 0.0, f"price closed {abs(distance):.2f} ATR past EMA_slow - trend structure broken"

    if touched:
        return 1.0, (
            f"candle wicked into EMA_fast and closed back {side} it "
            f"({distance:.2f} ATR away) - the textbook pullback entry"
        )
    if distance <= 0.5:
        return 0.85, f"price is {distance:.2f} ATR {side} EMA_fast - within the median pullback"
    if distance <= settings.pullback_max_atr_distance:
        return 0.65, (
            f"price is {distance:.2f} ATR {side} EMA_fast - a normal pullback distance"
        )
    if distance <= 2.0:
        return 0.3, f"price is {distance:.2f} ATR {side} EMA_fast - mildly extended"
    return 0.0, f"price is {distance:.2f} ATR {side} EMA_fast - extended, entering here is chasing"


# ---------------------------------------------------------------------------
# Component: momentum
# ---------------------------------------------------------------------------
def momentum_fraction(
    momentum: MomentumAnalysis, direction: str, settings: StrategySettings
) -> tuple[float, str]:
    """Grade RSI, MACD and ADX, one third each.

    Requirement 14 explicitly does not want every indicator to agree before a
    score is produced, so this is a count rather than an AND: two of three gives
    two thirds of the weight. Momentum carries the joint-largest weight because a
    perfectly aligned setup that is not moving tends not to travel.
    """
    if not momentum.available:
        return 0.0, f"momentum unavailable ({momentum.reason})"

    assert momentum.rsi is not None
    assert momentum.macd_histogram is not None
    assert momentum.adx is not None

    if direction == DIRECTION_LONG:
        rsi_ok = settings.rsi_long_min <= momentum.rsi <= settings.rsi_long_max
        rsi_band = f"{settings.rsi_long_min:.0f}-{settings.rsi_long_max:.0f}"
        macd_ok = momentum.macd_histogram > 0
    else:
        rsi_ok = settings.rsi_short_min <= momentum.rsi <= settings.rsi_short_max
        rsi_band = f"{settings.rsi_short_min:.0f}-{settings.rsi_short_max:.0f}"
        macd_ok = momentum.macd_histogram < 0

    adx_ok = momentum.adx_trending
    earned = int(rsi_ok) + int(macd_ok) + int(adx_ok)

    detail = (
        f"RSI {momentum.rsi:.1f} ({'in' if rsi_ok else 'outside'} {rsi_band}), "
        f"MACD histogram {momentum.macd_histogram:+.5f} "
        f"({'agrees' if macd_ok else 'opposes'}), "
        f"ADX {momentum.adx:.1f} "
        f"({'above' if adx_ok else 'below'} {settings.adx_trend_threshold:.0f})"
    )
    return earned / 3.0, detail


# ---------------------------------------------------------------------------
# Component: market structure
# ---------------------------------------------------------------------------
def structure_fraction(
    structure: MarketStructure, direction: str
) -> tuple[float, str]:
    """Grade swing structure and break of structure together."""
    if not structure.available:
        return 0.0, f"structure unavailable ({structure.reason})"

    aligned = structure.bullish if direction == DIRECTION_LONG else structure.bearish
    opposed = structure.bearish if direction == DIRECTION_LONG else structure.bullish
    bos_aligned = structure.bos == (BOS_BULLISH if direction == DIRECTION_LONG else "bearish")
    bos_text = f", {structure.bos} BOS" if structure.bos else ", no BOS"

    if aligned and bos_aligned:
        return 1.0, f"{structure.label} structure{bos_text}"
    if aligned:
        return 0.75, f"{structure.label} structure{bos_text}"
    if not aligned and not opposed:
        return (0.6 if bos_aligned else 0.35), f"ranging structure{bos_text}"
    return 0.0, f"{structure.label} structure opposes the trade{bos_text}"


# ---------------------------------------------------------------------------
# Component: support / resistance context
# ---------------------------------------------------------------------------
def levels_fraction(
    context: MarketContext, direction: str
) -> tuple[float, str]:
    """Grade the space between entry and the nearest opposing level, in ATR.

    Scale-free by using ATR: 20 pips of room is generous on a quiet EURUSD hour
    and cramped on gold. Below 0.75 ATR of room the component earns nothing,
    which is the engine's way of saying "the level is right there".
    """
    levels = context.entry.levels
    if not levels.available:
        return 0.0, f"no confirmed levels to measure room against ({levels.reason})"

    distance_atr = (
        levels.resistance_atr if direction == DIRECTION_LONG else levels.support_atr
    )
    if distance_atr is None:
        opposing = "resistance" if direction == DIRECTION_LONG else "support"
        return 1.0, f"no confirmed {opposing} in the way - clear air"

    fraction = _linear(distance_atr, 0.75, 3.0)
    opposing = "resistance" if direction == DIRECTION_LONG else "support"
    verdict = "ample" if fraction >= 0.9 else ("workable" if fraction >= 0.5 else "cramped")
    return fraction, f"{distance_atr:.2f} ATR of room to the nearest {opposing} ({verdict})"


# ---------------------------------------------------------------------------
# Component: volatility regime
# ---------------------------------------------------------------------------
def volatility_fraction(volatility: VolatilityAnalysis) -> tuple[float, str]:
    """Grade whether the ATR regime suits a trend-pullback entry.

    Low volatility is discounted because pullbacks barely travel, and high
    volatility is discounted more heavily because stops get run while the
    direction may still be right. Neither is a veto - this is the smallest
    component precisely because regime is context, not direction.
    """
    if not volatility.available or volatility.atr_percent is None:
        return 0.0, f"volatility unavailable ({volatility.reason})"

    percent = volatility.atr_percent
    if volatility.regime == VOLATILITY_NORMAL:
        return 1.0, f"ATR {percent:.3f}% of price - normal regime"
    if volatility.regime == VOLATILITY_LOW:
        return 0.5, f"ATR {percent:.3f}% of price - quiet regime, moves may be small"
    if volatility.regime == VOLATILITY_HIGH:
        return 0.25, f"ATR {percent:.3f}% of price - elevated regime, wider stop required"
    return 0.0, f"ATR {percent:.3f}% of price - regime unclassified"  # pragma: no cover


# ---------------------------------------------------------------------------
# Component: risk/reward headroom
# ---------------------------------------------------------------------------
def risk_reward_fraction(plan: RiskPlan | None, direction: str, settings: StrategySettings) -> tuple[float, str]:
    """Grade whether this plan's own target fits before the next level.

    Deliberately correlated with ``levels``: it measures the same distance in R
    multiples rather than ATR. A level immediately overhead is therefore
    penalised twice, which is intended - such a setup fails for two distinct
    reasons (no chart space, and a target the market cannot reach cleanly).
    """
    if plan is None or not plan.valid:
        return 0.0, "no valid trade plan to evaluate"
    if plan.room_r is None:
        opposing = "resistance" if direction == DIRECTION_LONG else "support"
        return 1.0, f"no confirmed {opposing} before the target - full {settings.min_risk_reward:.1f}R is available"
    fraction = _clamp(plan.room_r / settings.min_risk_reward)
    verdict = "target fits inside the level" if plan.room_r >= settings.min_risk_reward else "target sits beyond the level"
    return fraction, f"{plan.room_r:.2f}R of room before the level ({verdict})"


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def score_candidate(
    context: MarketContext,
    direction: str,
    plan: RiskPlan | None,
    settings: StrategySettings,
) -> ScoreBreakdown:
    """Compute the full weighted score for one direction.

    The weight names follow the default H4/H1 configuration, while the values
    come from whatever timeframes are configured, strongest first. That mapping
    is recorded in the signal's snapshot, so a customised configuration is never
    ambiguous when the journal is read back.
    """
    weights = settings.weights
    components: list[ScoreComponent] = []

    # Looked up by configured name, not by position: a timeframe whose data is
    # missing is absent from context.contexts, and scoring positionally would
    # silently attribute one timeframe's trend to another.
    higher = (
        context.by_timeframe(settings.context_timeframes[0])
        if settings.context_timeframes
        else None
    )
    intermediate = (
        context.by_timeframe(settings.context_timeframes[1])
        if len(settings.context_timeframes) > 1
        else None
    )

    if higher is not None:
        fraction, detail = alignment_fraction(higher.trend.label, direction)
        components.append(
            ScoreComponent("h4_alignment", weights.h4_alignment, fraction, f"{higher.timeframe}: {detail}")
        )
    elif settings.context_timeframes:
        components.append(
            ScoreComponent(
                "h4_alignment",
                weights.h4_alignment,
                0.0,
                f"no data for {settings.context_timeframes[0]}",
            )
        )

    if intermediate is not None:
        fraction, detail = alignment_fraction(intermediate.trend.label, direction)
        components.append(
            ScoreComponent("h1_alignment", weights.h1_alignment, fraction, f"{intermediate.timeframe}: {detail}")
        )
    elif len(settings.context_timeframes) > 1:
        components.append(
            ScoreComponent(
                "h1_alignment",
                weights.h1_alignment,
                0.0,
                f"no data for {settings.context_timeframes[1]}",
            )
        )

    fraction, detail = entry_trend_fraction(context.entry, direction)
    components.append(ScoreComponent("m15_trend", weights.m15_trend, fraction, detail))

    fraction, detail = pullback_fraction(context.entry.snapshot, direction, settings)
    components.append(ScoreComponent("pullback", weights.pullback, fraction, detail))

    fraction, detail = momentum_fraction(context.entry.momentum, direction, settings)
    components.append(ScoreComponent("momentum", weights.momentum, fraction, detail))

    fraction, detail = structure_fraction(context.entry.structure, direction)
    components.append(ScoreComponent("structure", weights.structure, fraction, detail))

    fraction, detail = levels_fraction(context, direction)
    components.append(ScoreComponent("levels", weights.levels, fraction, detail))

    fraction, detail = volatility_fraction(context.entry.volatility)
    components.append(ScoreComponent("volatility", weights.volatility, fraction, detail))

    fraction, detail = risk_reward_fraction(plan, direction, settings)
    components.append(ScoreComponent("risk_reward", weights.risk_reward, fraction, detail))

    max_points = weights.total
    earned = sum(component.points for component in components)
    # Normalised so the score is 0-100 even if an operator re-weights the model.
    total = int(round(_clamp(earned / max_points, 0.0, 1.0) * 100)) if max_points > 0 else 0

    return ScoreBreakdown(components=tuple(components), max_points=max_points, total=total)


__all__ = [
    "alignment_fraction",
    "entry_trend_fraction",
    "levels_fraction",
    "momentum_fraction",
    "pullback_fraction",
    "risk_reward_fraction",
    "score_candidate",
    "structure_fraction",
    "volatility_fraction",
]
