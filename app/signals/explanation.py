"""Signal explanation and immutable context snapshot.

Phase-2 requirements 30, 31, 39 and 48.

Two outputs are produced from the same computed values:

* :func:`render_explanation` - the human-readable block printed by the CLI and
  stored in ``signals.explanation``. Every line is built from calculated numbers;
  none of it is fixed prose that could drift out of step with the logic.
* :func:`build_snapshot` - the machine-readable context stored in
  ``signals.context_json``. This is what makes a stored signal reproducible
  (requirement 47) and immutable (requirement 39): the exact indicator values,
  trend labels, structure, levels and plan are frozen in the row, so re-reading an
  old signal years later cannot silently change because a newer candle arrived.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping

from app.analysis.context import MarketContext, TimeframeAnalysis
from app.signals.models import (
    SIGNAL_BUY,
    SIGNAL_SELL,
    CandidateEvaluation,
)
from app.signals.settings import StrategySettings

#: Shown on every explanation. Requirement 53 requires these statements to be
#: explicit; repeating them where a user actually reads a signal is the point.
DISCLAIMER_LINES: tuple[str, ...] = (
    "A signal score is not a probability of profit.",
    "Historical/technical analysis does not guarantee future performance.",
)


def _finite(value: Any) -> float | None:
    """Convert a value to a JSON-safe number, mapping NaN/inf to ``None``.

    ``None`` is used rather than ``0`` so a consumer can still tell "not
    available" from "measured as zero".
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _price(value: float | None, digits: int) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    return f"{value:.{digits}f}"


def render_explanation(
    context: MarketContext,
    chosen: CandidateEvaluation | None,
    alternate: CandidateEvaluation | None,
    signal_type: str,
    settings: StrategySettings,
) -> tuple[str, ...]:
    """Build the full multi-line explanation for a decision."""
    lines: list[str] = []
    digits = context.digits

    lines.append(
        f"{settings.strategy_name} {settings.strategy_version} | "
        f"{context.symbol} {context.signal_timeframe}"
    )
    lines.append(
        f"Candle {context.candle_timestamp.strftime('%Y-%m-%d %H:%M')} UTC "
        f"(closed {context.signal_moment.strftime('%Y-%m-%d %H:%M')} UTC)"
    )
    lines.append("")

    if context.problems:
        lines.append("DATA PROBLEMS (a signal cannot be trusted from incomplete history):")
        for problem in context.problems:
            lines.append(f"✗ {problem}")
        lines.append("")

    lines.append("MARKET CONTEXT (higher timeframes as knowable at signal time):")
    for analysis in context.all_timeframes:
        trend = analysis.trend.label or "unknown"
        lines.append(
            f"  {analysis.timeframe:<4} trend={trend:<15} "
            f"structure={analysis.structure.label:<8} bars={analysis.bars}"
        )
    lines.append("")

    if chosen is None:
        lines.append("DECISION: WAIT")
        lines.append(f"Score: 0/{100}")
        lines.append("")
        lines.append("No direction could be evaluated from the available data.")
        lines.extend(_disclaimer())
        return tuple(lines)

    lines.append(f"DECISION: {signal_type}  (candidate direction: {chosen.direction})")
    threshold = settings.min_signal_score
    lines.append(f"Score: {chosen.score}/100  (minimum to act: {threshold:.0f}/100)")

    if signal_type == SIGNAL_BUY or signal_type == SIGNAL_SELL:
        lines.append(
            "The score met the threshold and every hard requirement was satisfied."
        )
    elif not chosen.hard_requirements_met:
        # Name the blocking condition. "A hard requirement failed" is true but
        # leaves the reader hunting through the list below for which one.
        blocking = chosen.failed_hard_checks[0]
        extra = len(chosen.failed_hard_checks) - 1
        lines.append(
            f"No trade: {blocking.detail}."
            + (f" {extra} further hard requirement(s) also failed." if extra > 0 else "")
        )
    else:
        lines.append(
            f"No trade: every hard requirement was satisfied, but the score of "
            f"{chosen.score}/100 did not reach the configured minimum of "
            f"{threshold:.0f}/100. The threshold is configuration, not a measured "
            f"edge - Phase 3 is what would test it."
        )
    lines.append("")

    met = [check for check in chosen.checks if check.ok]
    failed = [check for check in chosen.checks if not check.ok]

    if met:
        lines.append("PASSED:")
        for check in met:
            lines.append(f"  {check.render()}")
        lines.append("")

    if failed:
        label = "PROBLEMS:" if not chosen.hard_requirements_met else "NOT MET:"
        lines.append(label)
        for check in failed:
            marker = "✗" if check.hard else "…"
            lines.append(f"  {marker} {check.detail}" + ("" if check.hard else " (scored, not blocking)"))
        lines.append("")

    lines.append("SCORE BREAKDOWN:")
    for component in chosen.breakdown.components:
        lines.append(f"  {component.render()}")
    lines.append(f"  TOTAL: {chosen.score}/100")
    lines.append("")

    if chosen.plan is not None and chosen.plan.valid:
        plan = chosen.plan
        lines.append("RISK (Signal Reference Entry - not a promised fill price):")
        lines.append(f"  reference entry: {_price(plan.reference_entry, digits)}")
        lines.append(
            f"  stop loss:       {_price(plan.stop_loss, digits)} "
            f"({plan.stop_distance_atr:.2f} ATR risk = {_price(plan.risk, digits)})"
        )
        lines.append(
            f"  take profit:     {_price(plan.take_profit, digits)} "
            f"(1:{plan.risk_reward:.2f} reward:risk)"
        )
        if plan.room_r is not None:
            lines.append(f"  room to level:   {plan.room_r:.2f}R before the nearest opposing level")
        lines.append("")

    lines.append("SUPPORT / RESISTANCE:")
    for line in context.entry.levels.describe():
        lines.append(f"  {line}")
    lines.append("")

    if chosen.warnings:
        lines.append("WARNINGS:")
        for warning in chosen.warnings:
            lines.append(f"  ⚠ {warning}")
        lines.append("")

    if alternate is not None:
        lines.append(
            f"OPPOSITE DIRECTION ({alternate.direction}): score {alternate.score}/100, "
            f"{len(alternate.failed_hard_checks)} hard requirement(s) unmet"
        )
        lines.append("")

    lines.extend(_disclaimer())
    return tuple(lines)


def _disclaimer() -> list[str]:
    return [f"! {line}" for line in DISCLAIMER_LINES]


def _timeframe_snapshot(analysis: TimeframeAnalysis) -> dict[str, Any]:
    """Freeze one timeframe's full analysis state."""
    snapshot = analysis.snapshot
    structure = analysis.structure
    levels = analysis.levels
    momentum = analysis.momentum
    return {
        "timeframe": analysis.timeframe,
        "bars": analysis.bars,
        "first_timestamp": None
        if analysis.first_timestamp is None
        else analysis.first_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "last_timestamp": None
        if analysis.last_timestamp is None
        else analysis.last_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "candle": {
            "timestamp": snapshot.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "open": _finite(snapshot.open),
            "high": _finite(snapshot.high),
            "low": _finite(snapshot.low),
            "close": _finite(snapshot.close),
            "tick_volume": snapshot.tick_volume,
            "real_volume": snapshot.real_volume,
            "spread": snapshot.spread,
        },
        "indicators": {
            "ema_fast": _finite(snapshot.ema_fast),
            "ema_slow": _finite(snapshot.ema_slow),
            "ema_long": _finite(snapshot.ema_long),
            "rsi": _finite(snapshot.rsi),
            "macd": _finite(snapshot.macd),
            "macd_signal": _finite(snapshot.macd_signal),
            "macd_histogram": _finite(snapshot.macd_histogram),
            "adx": _finite(snapshot.adx),
            "plus_di": _finite(snapshot.plus_di),
            "minus_di": _finite(snapshot.minus_di),
            "atr": _finite(snapshot.atr),
            "atr_percent": _finite(snapshot.atr_percent),
            "volume_ratio": _finite(snapshot.volume_ratio),
        },
        "trend": analysis.trend.to_dict(),
        "momentum": {
            "available": momentum.available,
            "bias": momentum.bias,
            "rsi_bullish": momentum.rsi_bullish,
            "macd_bullish": momentum.macd_bullish,
            "adx_trending": momentum.adx_trending,
            "rsi_extreme": momentum.rsi_extreme,
        },
        "volatility": {
            "available": analysis.volatility.available,
            "regime": analysis.volatility.regime,
            "atr_percent": _finite(analysis.volatility.atr_percent),
        },
        "structure": {
            "available": structure.available,
            "label": structure.label,
            "bos": structure.bos,
            "confirmed_swings": structure.confirmed_count,
            "higher_high": structure.higher_high,
            "higher_low": structure.higher_low,
            "lower_high": structure.lower_high,
            "lower_low": structure.lower_low,
            "last_swing_high": None
            if structure.last_swing_high is None
            else _finite(structure.last_swing_high.price),
            "last_swing_low": None
            if structure.last_swing_low is None
            else _finite(structure.last_swing_low.price),
            "reason": structure.reason,
        },
        "levels": {
            "available": levels.available,
            "support": _finite(levels.support),
            "resistance": _finite(levels.resistance),
            "distance_to_support": _finite(levels.distance_to_support),
            "distance_to_resistance": _finite(levels.distance_to_resistance),
            "support_atr": _finite(levels.support_atr),
            "resistance_atr": _finite(levels.resistance_atr),
        },
    }


def build_snapshot(
    context: MarketContext,
    chosen: CandidateEvaluation | None,
    alternate: CandidateEvaluation | None,
    settings: StrategySettings,
) -> Mapping[str, Any]:
    """Freeze everything that produced the decision into a JSON-ready mapping.

    Wall-clock values are deliberately excluded. ``generated_at`` lives in its own
    column, because putting it here would make the snapshot differ between two runs
    over identical market data - and then "the snapshot is reproducible" would be
    untestable, which is precisely the property requirement 47 needs. Everything
    that remains is a pure function of the candles.
    """
    snapshot: dict[str, Any] = {
        "strategy": {
            "name": settings.strategy_name,
            "version": settings.strategy_version,
            "settings": settings.safe_summary(),
        },
        "symbol": context.symbol,
        "signal_timeframe": context.signal_timeframe,
        "context_timeframes": list(settings.context_timeframes),
        "candle_timestamp": context.candle_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "signal_moment": context.signal_moment.strftime("%Y-%m-%d %H:%M:%S"),
        "price": _finite(context.price),
        "digits": context.digits,
        "point": _finite(context.point),
        "spread_points": _finite(context.spread_points),
        "data_problems": list(context.problems),
        "timeframes": {analysis.timeframe: _timeframe_snapshot(analysis) for analysis in context.all_timeframes},
    }

    if chosen is not None:
        snapshot["evaluated"] = {
            "direction": chosen.direction,
            "score": chosen.score,
            "hard_requirements_met": chosen.hard_requirements_met,
            "checks": [
                {"name": check.name, "ok": check.ok, "hard": check.hard, "detail": check.detail}
                for check in chosen.checks
            ],
            "score_components": [
                {
                    "name": component.name,
                    "weight": component.weight,
                    "fraction": round(component.fraction, 6),
                    "points": round(component.points, 6),
                    "detail": component.detail,
                }
                for component in chosen.breakdown.components
            ],
            "warnings": list(chosen.warnings),
            "plan": None
            if chosen.plan is None
            else {
                "direction": chosen.plan.direction,
                "reference_entry": _finite(chosen.plan.reference_entry),
                "stop_loss": _finite(chosen.plan.stop_loss),
                "take_profit": _finite(chosen.plan.take_profit),
                "risk": _finite(chosen.plan.risk),
                "reward": _finite(chosen.plan.reward),
                "risk_reward": _finite(chosen.plan.risk_reward),
                "atr": _finite(chosen.plan.atr),
                "stop_distance_atr": _finite(chosen.plan.stop_distance_atr),
                "room_r": _finite(chosen.plan.room_r),
                "valid": chosen.plan.valid,
                "reason": chosen.plan.reason,
            },
        }

    if alternate is not None:
        snapshot["alternate"] = {
            "direction": alternate.direction,
            "score": alternate.score,
            "hard_requirements_met": alternate.hard_requirements_met,
            "failed_hard_checks": [check.detail for check in alternate.failed_hard_checks],
        }

    return snapshot


def snapshot_json(snapshot: Mapping[str, Any]) -> str:
    """Serialise a snapshot deterministically (sorted keys, no NaN).

    Sorted keys and a fixed separator keep the stored text byte-stable for
    identical inputs, which is what makes the reproducibility test meaningful.
    """
    return json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False)


__all__ = [
    "DISCLAIMER_LINES",
    "build_snapshot",
    "render_explanation",
    "snapshot_json",
]
