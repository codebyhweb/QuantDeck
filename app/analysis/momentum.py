"""Momentum analysis from RSI, MACD and ADX.

Phase-2 requirements 14 and 15. Each indicator is exposed as its own boolean and
the strategy layer decides how much each one counts, rather than this module
inventing a blend that the score would then double-count.

Requirement 15 in particular: an extreme RSI is *context*, not a reversal
signal. ``rsi_extreme`` is reported and shown as a warning; nothing here turns
``RSI > 70`` into a sell.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.analysis.indicators import IndicatorSnapshot
from app.signals.settings import StrategySettings

#: Momentum direction labels.
MOMENTUM_BULLISH = "bullish"
MOMENTUM_BEARISH = "bearish"
MOMENTUM_MIXED = "mixed"

#: RSI extreme labels (requirement 15).
RSI_OVERBOUGHT = "overbought"
RSI_OVERSOLD = "oversold"


@dataclass(frozen=True, slots=True)
class MomentumAnalysis:
    """Momentum state at one candle, indicator by indicator."""

    available: bool
    rsi: float | None
    macd: float | None
    macd_signal: float | None
    macd_histogram: float | None
    adx: float | None
    plus_di: float | None
    minus_di: float | None

    rsi_bullish: bool
    rsi_bearish: bool
    macd_bullish: bool
    macd_bearish: bool
    adx_trending: bool
    rsi_extreme: str | None
    reason: str | None = None

    @property
    def bias(self) -> str:
        """Majority of the two directional indicators.

        ADX is excluded on purpose: it measures strength, not direction, so
        including it would let a strong downtrend read as "bullish momentum"
        whenever the trend were strong.
        """
        bullish = int(self.rsi_bullish) + int(self.macd_bullish)
        bearish = int(self.rsi_bearish) + int(self.macd_bearish)
        if bullish > bearish:
            return MOMENTUM_BULLISH
        if bearish > bullish:
            return MOMENTUM_BEARISH
        return MOMENTUM_MIXED

    @property
    def severely_bullish(self) -> bool:
        """Both directional indicators point up: a long entry is chasing.

        Used as a soft veto for shorts, matching requirement 21's "momentum should
        not be severely bullish".
        """
        return self.rsi_bullish and self.macd_bullish

    @property
    def severely_bearish(self) -> bool:
        """Both directional indicators point down: a long entry is catching a knife."""
        return self.rsi_bearish and self.macd_bearish

    def describe(self) -> list[str]:
        """Human-readable lines built from the actual values."""
        if not self.available:
            return [f"momentum unavailable ({self.reason})"]
        lines: list[str] = []
        if self.rsi is not None:
            state = "above 50" if self.rsi > 50 else ("below 50" if self.rsi < 50 else "at 50")
            lines.append(f"RSI = {self.rsi:.1f} ({state})")
        if self.macd_histogram is not None:
            direction = "positive" if self.macd_histogram > 0 else "negative"
            lines.append(f"MACD histogram = {self.macd_histogram:+.5f} ({direction})")
        if self.adx is not None:
            state = "trending" if self.adx_trending else "weak trend"
            lines.append(f"ADX = {self.adx:.1f} ({state})")
        return lines


def analyze_momentum(snapshot: IndicatorSnapshot, settings: StrategySettings) -> MomentumAnalysis:
    """Derive momentum flags from an indicator snapshot."""
    rsi = snapshot.rsi
    histogram = snapshot.macd_histogram
    adx = snapshot.adx

    required = (rsi, histogram, adx)
    if any(value is None for value in required):
        missing = [
            name
            for name, value in (("RSI", rsi), ("MACD histogram", histogram), ("ADX", adx))
            if value is None
        ]
        return MomentumAnalysis(
            available=False,
            rsi=rsi,
            macd=snapshot.macd,
            macd_signal=snapshot.macd_signal,
            macd_histogram=histogram,
            adx=adx,
            plus_di=snapshot.plus_di,
            minus_di=snapshot.minus_di,
            rsi_bullish=False,
            rsi_bearish=False,
            macd_bullish=False,
            macd_bearish=False,
            adx_trending=False,
            rsi_extreme=None,
            reason="insufficient history for " + ", ".join(missing),
        )

    assert rsi is not None and histogram is not None and adx is not None

    extreme: str | None = None
    if rsi >= settings.rsi_overbought:
        extreme = RSI_OVERBOUGHT
    elif rsi <= settings.rsi_oversold:
        extreme = RSI_OVERSOLD

    return MomentumAnalysis(
        available=True,
        rsi=rsi,
        macd=snapshot.macd,
        macd_signal=snapshot.macd_signal,
        macd_histogram=histogram,
        adx=adx,
        plus_di=snapshot.plus_di,
        minus_di=snapshot.minus_di,
        rsi_bullish=rsi > 50.0,
        rsi_bearish=rsi < 50.0,
        macd_bullish=histogram > 0.0,
        macd_bearish=histogram < 0.0,
        adx_trending=adx >= settings.adx_trend_threshold,
        rsi_extreme=extreme,
    )


__all__ = [
    "MOMENTUM_BEARISH",
    "MOMENTUM_BULLISH",
    "MOMENTUM_MIXED",
    "RSI_OVERBOUGHT",
    "RSI_OVERSOLD",
    "MomentumAnalysis",
    "analyze_momentum",
]
