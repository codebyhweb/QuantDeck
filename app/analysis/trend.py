"""Trend analysis from the EMA stack.

Phase-2 requirement 11. The classifications are *analytical conditions*, not
predictions: "strong bullish" describes the current ordering of three averages,
and says nothing about what happens next.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.analysis.indicators import IndicatorSnapshot
from app.signals.settings import (
    BEARISH_TRENDS,
    BULLISH_TRENDS,
    TREND_BEARISH,
    TREND_BULLISH,
    TREND_NEUTRAL,
    TREND_STRONG_BEARISH,
    TREND_STRONG_BULLISH,
)


def classify_ema_stack(
    ema_fast: float | None, ema_slow: float | None, ema_long: float | None
) -> str | None:
    """Classify the EMA ordering. ``None`` means "cannot be determined".

    That distinction matters: an unavailable EMA200 must not be reported as a
    neutral trend, because "neutral" is a real market state and "unknown" is a
    data problem that the signal engine has to refuse on.
    """
    if ema_fast is None or ema_slow is None or ema_long is None:
        return None
    if ema_fast > ema_slow > ema_long:
        return TREND_STRONG_BULLISH
    if ema_fast < ema_slow < ema_long:
        return TREND_STRONG_BEARISH
    if ema_fast > ema_slow:
        return TREND_BULLISH
    if ema_fast < ema_slow:
        return TREND_BEARISH
    return TREND_NEUTRAL


@dataclass(frozen=True, slots=True)
class TrendAnalysis:
    """The trend state of one timeframe at one candle."""

    available: bool
    label: str | None
    ema_fast: float | None
    ema_slow: float | None
    ema_long: float | None
    price: float
    #: Whether the candle closed above EMA_slow. ``None`` when EMA_slow is
    #: unavailable. The strategy requires this for the entry timeframe.
    price_above_slow: bool | None
    reason: str | None = None

    @property
    def bullish(self) -> bool:
        return self.label in BULLISH_TRENDS

    @property
    def bearish(self) -> bool:
        return self.label in BEARISH_TRENDS

    @property
    def neutral(self) -> bool:
        return self.label == TREND_NEUTRAL

    @property
    def strongly_bullish(self) -> bool:
        return self.label == TREND_STRONG_BULLISH

    @property
    def strongly_bearish(self) -> bool:
        return self.label == TREND_STRONG_BEARISH

    def describe(self, timeframe: str) -> str:
        if not self.available:
            return f"{timeframe} trend unavailable ({self.reason})"
        return f"{timeframe} {self.label}"

    def to_dict(self) -> dict[str, float | str | bool | None]:
        return {
            "available": self.available,
            "label": self.label,
            "ema_fast": self.ema_fast,
            "ema_slow": self.ema_slow,
            "ema_long": self.ema_long,
            "price_above_slow": self.price_above_slow,
        }


def analyze_trend(snapshot: IndicatorSnapshot) -> TrendAnalysis:
    """Classify the trend of the timeframe that produced *snapshot*.

    ``price_above_slow`` compares the candle's **close** with EMA_slow, not its
    high or low. Using the high would let an intrabar spike count as "price above
    the average" even when the bar closed below it.
    """
    label = classify_ema_stack(snapshot.ema_fast, snapshot.ema_slow, snapshot.ema_long)
    if label is None:
        missing = [
            name
            for name, value in (
                ("EMA_fast", snapshot.ema_fast),
                ("EMA_slow", snapshot.ema_slow),
                ("EMA_long", snapshot.ema_long),
            )
            if value is None
        ]
        reason = "insufficient history for " + ", ".join(missing)
        return TrendAnalysis(
            available=False,
            label=None,
            ema_fast=snapshot.ema_fast,
            ema_slow=snapshot.ema_slow,
            ema_long=snapshot.ema_long,
            price=snapshot.close,
            price_above_slow=None,
            reason=reason,
        )

    above = None if snapshot.ema_slow is None else snapshot.close > snapshot.ema_slow
    return TrendAnalysis(
        available=True,
        label=label,
        ema_fast=snapshot.ema_fast,
        ema_slow=snapshot.ema_slow,
        ema_long=snapshot.ema_long,
        price=snapshot.close,
        price_above_slow=above,
    )


__all__ = ["TrendAnalysis", "analyze_trend", "classify_ema_stack"]
