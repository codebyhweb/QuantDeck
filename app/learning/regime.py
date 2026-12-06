"""Point-in-time market regime classification (Section 22).

Uses only indicators and structure labels knowable at the completed decision candle.
Explicitly avoids look-ahead bias and assigns UNKNOWN when history is insufficient.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from app.learning.models import MarketRegime

# Configurable regime classification thresholds
ADX_TREND_THRESHOLD = 22.0
ADX_RANGE_THRESHOLD = 19.0
HIGH_VOLATILITY_ATR_PCT = 0.12  # 0.12% of price
LOW_VOLATILITY_ATR_PCT = 0.035  # 0.035% of price


def classify_regime(
    *,
    close: float,
    adx: float | None,
    atr: float | None,
    ema20: float | None,
    ema50: float | None,
    ema200: float | None,
    market_structure: str | None = None,
) -> MarketRegime:
    """Classify the prevailing market regime from point-in-time technical metrics.

    Parameters must be values computed from closed candles up to the decision moment.
    """
    if close <= 0:
        return MarketRegime.UNKNOWN

    # Missing critical indicator metrics defaults to UNKNOWN
    if adx is None or math.isnan(adx) or atr is None or math.isnan(atr):
        return MarketRegime.UNKNOWN

    atr_pct = (atr / close) * 100.0

    # 1. Extreme Volatility regimes
    if atr_pct >= HIGH_VOLATILITY_ATR_PCT and (adx is None or adx < ADX_TREND_THRESHOLD):
        return MarketRegime.HIGH_VOLATILITY

    if atr_pct <= LOW_VOLATILITY_ATR_PCT and (adx is None or adx < ADX_TREND_THRESHOLD):
        return MarketRegime.LOW_VOLATILITY

    # 2. Trending Regimes (ADX elevated + moving average alignment)
    if adx >= ADX_TREND_THRESHOLD and ema20 is not None and ema50 is not None:
        if ema20 > ema50 and close >= ema50:
            if market_structure != "bearish":
                return MarketRegime.TRENDING_BULLISH

        if ema20 < ema50 and close <= ema50:
            if market_structure != "bullish":
                return MarketRegime.TRENDING_BEARISH

    # 3. Ranging Regime (ADX subdued or structure in range)
    if adx <= ADX_RANGE_THRESHOLD or market_structure == "range":
        return MarketRegime.RANGING

    # 4. Secondary checks with full EMA stack if available
    if ema20 is not None and ema50 is not None and ema200 is not None:
        if ema20 > ema50 > ema200 and close > ema20:
            return MarketRegime.TRENDING_BULLISH
        if ema20 < ema50 < ema200 and close < ema20:
            return MarketRegime.TRENDING_BEARISH

    return MarketRegime.UNKNOWN


def classify_from_context_snapshot(snapshot: Mapping[str, Any]) -> MarketRegime:
    """Extract metrics from stored signal context or snapshot and classify regime."""
    close = float(snapshot.get("close") or snapshot.get("reference_entry_price") or 0.0)
    adx = snapshot.get("adx")
    atr = snapshot.get("atr")
    ema20 = snapshot.get("ema20")
    ema50 = snapshot.get("ema50")
    ema200 = snapshot.get("ema200")
    structure = snapshot.get("market_structure")

    return classify_regime(
        close=close,
        adx=float(adx) if adx is not None else None,
        atr=float(atr) if atr is not None else None,
        ema20=float(ema20) if ema20 is not None else None,
        ema50=float(ema50) if ema50 is not None else None,
        ema200=float(ema200) if ema200 is not None else None,
        market_structure=str(structure) if structure else None,
    )
