"""Volatility regime from ATR.

Phase-2 requirement 16. ``ATR / price`` is used rather than raw ATR so the same
thresholds mean the same thing for EURUSD (~1.10) and XAUUSD (~2000): a 0.1 ATR
is a large move on one and noise on the other.

The thresholds are deliberately wide and configurable. They describe a *regime*
for context and explanation; nothing here is a trade trigger, and the engine
never claims that "high volatility" predicts direction.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.analysis.indicators import IndicatorSnapshot
from app.signals.settings import StrategySettings

VOLATILITY_LOW = "low"
VOLATILITY_NORMAL = "normal"
VOLATILITY_HIGH = "high"


@dataclass(frozen=True, slots=True)
class VolatilityAnalysis:
    """ATR-based volatility state at one candle."""

    available: bool
    atr: float | None
    #: ATR as a percentage of close.
    atr_percent: float | None
    regime: str | None
    low_threshold: float
    high_threshold: float
    reason: str | None = None

    @property
    def is_low(self) -> bool:
        return self.regime == VOLATILITY_LOW

    @property
    def is_high(self) -> bool:
        return self.regime == VOLATILITY_HIGH

    def describe(self) -> str:
        if not self.available or self.atr_percent is None:
            return f"volatility unavailable ({self.reason})"
        return f"ATR = {self.atr:.5f} ({self.atr_percent:.3f}% of price, {self.regime})"


def analyze_volatility(
    snapshot: IndicatorSnapshot, settings: StrategySettings
) -> VolatilityAnalysis:
    """Classify the ATR/price regime."""
    atr_percent = snapshot.atr_percent
    if snapshot.atr is None or atr_percent is None:
        return VolatilityAnalysis(
            available=False,
            atr=snapshot.atr,
            atr_percent=atr_percent,
            regime=None,
            low_threshold=settings.volatility_low_atr_percent,
            high_threshold=settings.volatility_high_atr_percent,
            reason="insufficient history for ATR",
        )

    if atr_percent < settings.volatility_low_atr_percent:
        regime = VOLATILITY_LOW
    elif atr_percent > settings.volatility_high_atr_percent:
        regime = VOLATILITY_HIGH
    else:
        regime = VOLATILITY_NORMAL

    return VolatilityAnalysis(
        available=True,
        atr=snapshot.atr,
        atr_percent=atr_percent,
        regime=regime,
        low_threshold=settings.volatility_low_atr_percent,
        high_threshold=settings.volatility_high_atr_percent,
    )


__all__ = [
    "VOLATILITY_HIGH",
    "VOLATILITY_LOW",
    "VOLATILITY_NORMAL",
    "VolatilityAnalysis",
    "analyze_volatility",
]
