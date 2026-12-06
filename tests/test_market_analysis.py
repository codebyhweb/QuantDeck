"""Trend, momentum, volatility, level and structure analysis tests.

Phase-2 requirements 11-17 and 45.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd
import pytest

from app.analysis.levels import analyze_levels, nearest_levels
from app.analysis.momentum import (
    MOMENTUM_BEARISH,
    MOMENTUM_BULLISH,
    MOMENTUM_MIXED,
    RSI_OVERBOUGHT,
    RSI_OVERSOLD,
    analyze_momentum,
)
from app.analysis.structure import (
    BOS_BEARISH,
    BOS_BULLISH,
    SWING_HIGH,
    SWING_LOW,
    MarketStructure,
    SwingPoint,
    analyze_structure,
    confirmed_swings,
    find_swings,
)
from app.analysis.trend import analyze_trend, classify_ema_stack
from app.analysis.volatility import (
    VOLATILITY_HIGH,
    VOLATILITY_LOW,
    VOLATILITY_NORMAL,
    analyze_volatility,
)
from app.signals.settings import (
    STRUCTURE_BEARISH,
    STRUCTURE_BULLISH,
    TREND_BEARISH,
    TREND_BULLISH,
    TREND_NEUTRAL,
    TREND_STRONG_BEARISH,
    TREND_STRONG_BULLISH,
    StrategySettings,
)
from tests.conftest import (
    DEFAULT_WICK,
    MONDAY_MIDNIGHT,
    bearish_snapshot,
    bullish_snapshot,
    candles_from_closes,
    make_snapshot,
    zigzag,
)

SETTINGS = StrategySettings()
UTC = timezone.utc


def _frame(closes: list[float]) -> pd.DataFrame:
    return candles_from_closes(closes, start=MONDAY_MIDNIGHT)


# ---------------------------------------------------------------------------
# Trend (requirement 11)
# ---------------------------------------------------------------------------
class TestTrendClassification:
    @pytest.mark.parametrize(
        ("fast", "slow", "long", "expected"),
        [
            (3.0, 2.0, 1.0, TREND_STRONG_BULLISH),
            (3.0, 2.5, 4.0, TREND_BULLISH),
            (1.0, 2.0, 3.0, TREND_STRONG_BEARISH),
            (2.0, 2.5, 1.0, TREND_BEARISH),
            (2.0, 2.0, 1.0, TREND_NEUTRAL),
        ],
    )
    def test_classifies_the_ema_ordering(self, fast, slow, long, expected) -> None:
        assert classify_ema_stack(fast, slow, long) == expected

    def test_returns_none_when_an_average_is_unavailable(self) -> None:
        # "Unknown" is not "neutral". Neutral is a real market state; a missing
        # EMA200 must not masquerade as one, or the engine would trade on data it
        # does not have.
        assert classify_ema_stack(3.0, 2.0, None) is None

    def test_analysis_reports_unavailable_with_a_reason(self) -> None:
        result = analyze_trend(make_snapshot())
        assert result.available is False
        assert result.label is None
        assert "EMA_fast" in (result.reason or "")

    def test_bullish_analysis_records_price_side(self) -> None:
        result = analyze_trend(bullish_snapshot())
        assert result.available is True
        assert result.strongly_bullish and result.bullish
        assert result.price_above_slow is True

    def test_price_below_ema_slow_is_reported(self) -> None:
        result = analyze_trend(bullish_snapshot(close=1.10100, ema_slow=1.10200))
        assert result.bullish  # the EMAs are still stacked upward
        assert result.price_above_slow is False

    def test_close_decides_the_side_not_the_high(self) -> None:
        result = analyze_trend(
            make_snapshot(high=9.0, low=1.0, close=1.05, ema_fast=1.06, ema_slow=1.07, ema_long=1.08)
        )
        assert result.price_above_slow is False


# ---------------------------------------------------------------------------
# Momentum (requirements 14, 15)
# ---------------------------------------------------------------------------
class TestMomentum:
    def test_bullish_when_rsi_and_macd_agree(self) -> None:
        result = analyze_momentum(bullish_snapshot(), SETTINGS)
        assert result.available
        assert result.rsi_bullish and result.macd_bullish
        assert result.bias == MOMENTUM_BULLISH
        assert result.severely_bullish
        assert not result.severely_bearish

    def test_bearish_is_the_mirror(self) -> None:
        result = analyze_momentum(bearish_snapshot(), SETTINGS)
        assert result.bias == MOMENTUM_BEARISH
        assert result.severely_bearish
        assert not result.severely_bullish

    def test_conflicting_indicators_are_mixed_not_forced(self) -> None:
        # Requirement 14: the indicators are not required to agree.
        result = analyze_momentum(bullish_snapshot(macd_histogram=-0.0001), SETTINGS)
        assert result.bias == MOMENTUM_MIXED
        assert not result.severely_bullish
        assert not result.severely_bearish

    def test_adx_measures_strength_not_direction(self) -> None:
        # A strong downtrend has a high ADX; it must not read as bullish momentum.
        result = analyze_momentum(bearish_snapshot(adx=40.0), SETTINGS)
        assert result.adx_trending
        assert result.bias == MOMENTUM_BEARISH

    def test_overbought_is_context_not_a_reversal(self) -> None:
        # Requirement 15: RSI > 70 is reported and never turned into a SELL.
        result = analyze_momentum(bullish_snapshot(rsi=78.0), SETTINGS)
        assert result.rsi_extreme == RSI_OVERBOUGHT
        assert result.rsi_bullish

    def test_oversold_is_context_not_a_reversal(self) -> None:
        result = analyze_momentum(bearish_snapshot(rsi=22.0), SETTINGS)
        assert result.rsi_extreme == RSI_OVERSOLD
        assert result.rsi_bearish

    def test_unavailable_when_inputs_are_missing(self) -> None:
        result = analyze_momentum(make_snapshot(), SETTINGS)
        assert result.available is False
        assert result.bias == MOMENTUM_MIXED
        assert not result.severely_bullish and not result.severely_bearish

    def test_describe_uses_the_actual_values(self) -> None:
        lines = analyze_momentum(bullish_snapshot(), SETTINGS).describe()
        assert any("56.0" in line for line in lines)
        assert any("26.0" in line for line in lines)


# ---------------------------------------------------------------------------
# Volatility (requirement 16)
# ---------------------------------------------------------------------------
class TestVolatility:
    def test_normal_regime(self) -> None:
        result = analyze_volatility(bullish_snapshot(atr_percent=0.09), SETTINGS)
        assert result.available
        assert result.regime == VOLATILITY_NORMAL
        assert not result.is_low and not result.is_high

    def test_low_regime(self) -> None:
        assert analyze_volatility(bullish_snapshot(atr_percent=0.01), SETTINGS).regime == VOLATILITY_LOW

    def test_high_regime(self) -> None:
        assert analyze_volatility(bullish_snapshot(atr_percent=0.80), SETTINGS).regime == VOLATILITY_HIGH

    def test_thresholds_are_reported_for_auditability(self) -> None:
        result = analyze_volatility(bullish_snapshot(), SETTINGS)
        assert result.low_threshold == SETTINGS.volatility_low_atr_percent
        assert result.high_threshold == SETTINGS.volatility_high_atr_percent

    def test_unavailable_without_atr(self) -> None:
        result = analyze_volatility(make_snapshot(), SETTINGS)
        assert result.available is False
        assert result.regime is None

    def test_describe_includes_the_percentage(self) -> None:
        assert "0.090%" in analyze_volatility(bullish_snapshot(), SETTINGS).describe()


# ---------------------------------------------------------------------------
# Support / resistance (requirement 17)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Levels:
    """Minimal stand-in exposing the two attributes ``analyze_levels`` reads.

    ``analyze_levels`` takes the structure object rather than a frame, so a unit
    test can state a known set of levels instead of reverse-engineering a candle
    series that produces them.
    """

    swing_highs: tuple[float, ...]
    swing_lows: tuple[float, ...]


class TestLevels:
    def test_nearest_support_and_resistance(self) -> None:
        result = analyze_levels(1.10, _Levels((1.12, 1.15, 1.20), (1.05, 1.08, 1.02)), 0.001)  # type: ignore[arg-type]

        assert result.available
        assert result.support == pytest.approx(1.08)  # highest low below price
        assert result.resistance == pytest.approx(1.12)  # lowest high above price
        assert result.distance_to_support == pytest.approx(0.02)
        assert result.distance_to_resistance == pytest.approx(0.02)

    def test_distances_in_atr_units(self) -> None:
        result = analyze_levels(1.10, _Levels((1.13,), (1.07,)), 0.01)  # type: ignore[arg-type]
        assert result.support_atr == pytest.approx(3.0)
        assert result.resistance_atr == pytest.approx(3.0)

    def test_no_level_above_means_clear_air(self) -> None:
        result = analyze_levels(1.10, _Levels((1.01,), (1.05,)), 0.001)  # type: ignore[arg-type]
        assert result.resistance is None
        assert result.distance_to_resistance is None
        assert result.has_resistance_above is False

    def test_unavailable_without_any_swings(self) -> None:
        result = analyze_levels(1.10, _Levels((), ()), 0.001)  # type: ignore[arg-type]
        assert result.available is False
        assert result.support is None and result.resistance is None

    def test_atr_units_are_none_when_atr_is_unusable(self) -> None:
        result = analyze_levels(1.10, _Levels((1.12,), (1.08,)), 0.0)  # type: ignore[arg-type]
        assert result.support_atr is None
        assert result.distance_to_support == pytest.approx(0.02)

    def test_describe_reports_both_sides(self) -> None:
        lines = analyze_levels(1.10, _Levels((1.12,), (1.08,)), 0.001).describe()  # type: ignore[arg-type]
        assert any("support" in line for line in lines)
        assert any("resistance" in line for line in lines)

    def test_nearest_levels_helper(self) -> None:
        timestamp = datetime(2026, 10, 5, tzinfo=UTC)
        swings = [
            SwingPoint(1, timestamp, 1.15, SWING_HIGH, 3),
            SwingPoint(2, timestamp, 1.05, SWING_LOW, 4),
        ]
        support, resistance = nearest_levels(1.10, swings)
        assert support == pytest.approx(1.05)
        assert resistance == pytest.approx(1.15)


# ---------------------------------------------------------------------------
# Swing points (requirement 12)
# ---------------------------------------------------------------------------
class TestSwingDetection:
    def test_a_peak_and_a_trough_are_both_found(self) -> None:
        closes = [1.00, 1.02, 1.04, 1.06, 1.04, 1.02, 1.00, 0.98, 1.00, 1.02, 1.04]
        swings = find_swings(_frame(closes), 2, 2)
        kinds = {swing.kind for swing in swings}
        assert SWING_HIGH in kinds
        assert SWING_LOW in kinds

    def test_plateaus_are_not_counted_as_swings(self) -> None:
        # "Strictly greater" is what makes the output reproducible: with ties
        # allowed, a flat top would produce an arbitrary number of swing points
        # depending on iteration order.
        closes = [1.00, 1.02, 1.04, 1.06, 1.06, 1.06, 1.04, 1.02, 1.00]
        swings = find_swings(_frame(closes), 2, 2)
        assert [swing for swing in swings if swing.is_high] == []

    def test_rejects_invalid_neighbourhood_sizes(self) -> None:
        with pytest.raises(ValueError, match="swing_left"):
            find_swings(pd.DataFrame({"high": [], "low": []}), 0, 2)

    def test_too_short_a_frame_yields_no_swings(self) -> None:
        frame = pd.DataFrame({"high": [1.0, 1.1], "low": [0.9, 1.0]})
        assert find_swings(frame, 2, 2) == []

    def test_the_final_bars_cannot_be_classified(self) -> None:
        # A peak on the last bar is genuinely unconfirmed, so it must not be
        # reported even though it is obviously the highest point in the frame.
        closes = [1.00, 1.02, 1.00, 1.02, 1.00, 1.02, 1.00, 1.50]
        swings = find_swings(_frame(closes), 2, 2)
        assert all(swing.index <= len(closes) - 3 for swing in swings)


class TestSwingConfirmation:
    """Requirement 44: a swing is only knowable ``swing_right`` bars later."""

    @staticmethod
    def _point(index: int, confirmed: int) -> SwingPoint:
        return SwingPoint(index, datetime(2026, 10, 5, tzinfo=UTC), 1.2, SWING_HIGH, confirmed)

    def test_confirmed_index_lags_by_swing_right(self) -> None:
        point = self._point(10, 12)
        assert confirmed_swings([point], 11) == []
        assert confirmed_swings([point], 12) == [point]

    def test_a_swing_still_inside_the_window_is_excluded(self) -> None:
        assert confirmed_swings([self._point(5, 7)], 6) == []


# ---------------------------------------------------------------------------
# Market structure and break of structure (requirements 12, 13)
# ---------------------------------------------------------------------------
class TestMarketStructure:
    def test_unavailable_on_an_empty_frame(self) -> None:
        frame = pd.DataFrame(
            {"timestamp": pd.to_datetime([], utc=True), "high": [], "low": [], "close": []}
        )
        result = analyze_structure(frame, SETTINGS)
        assert result.available is False
        assert "no candles" in (result.reason or "")

    def test_flat_market_has_no_structure_to_report(self) -> None:
        # A perfectly flat series contains no strictly-greater swing point, so the
        # engine says "unavailable" rather than inventing a range.
        result = analyze_structure(_frame([1.10] * 40), SETTINGS)
        assert result.available is False
        assert "no confirmed swing" in (result.reason or "")

    def test_bullish_structure_from_higher_highs_and_higher_lows(self) -> None:
        closes = zigzag([1.10, 1.14, 1.12, 1.18, 1.16, 1.22], bars_per_leg=6)
        result = analyze_structure(_frame(closes), SETTINGS)

        assert result.available
        assert result.label == STRUCTURE_BULLISH
        assert result.higher_high is True
        assert result.higher_low is True

    def test_bearish_structure_from_lower_highs_and_lower_lows(self) -> None:
        closes = zigzag([1.22, 1.18, 1.20, 1.14, 1.16, 1.10], bars_per_leg=6)
        result = analyze_structure(_frame(closes), SETTINGS)

        assert result.label == STRUCTURE_BEARISH
        assert result.lower_high is True
        assert result.lower_low is True

    def test_swing_levels_are_exposed_for_the_level_analysis(self) -> None:
        closes = zigzag([1.10, 1.14, 1.12, 1.18, 1.16, 1.22], bars_per_leg=6)
        result = analyze_structure(_frame(closes), SETTINGS)
        assert isinstance(result, MarketStructure)
        assert result.swing_highs and result.swing_lows
        assert result.confirmed_count == len(result.swing_highs) + len(result.swing_lows)


class TestBreakOfStructure:
    """The documented rule: a *close* beyond the most recent confirmed swing."""

    #: Rises to a confirmed swing high at 1.10 (index 6), pulls back, then closes
    #: above that high on the final bar.
    BULLISH_BREAK = [
        1.00, 1.02, 1.04, 1.06, 1.08, 1.09, 1.10, 1.09, 1.08, 1.07, 1.06, 1.07, 1.09, 1.11, 1.13
    ]
    #: The mirror image, breaking a confirmed swing low at 1.90.
    BEARISH_BREAK = [
        2.00, 1.98, 1.96, 1.94, 1.92, 1.91, 1.90, 1.91, 1.92, 1.93, 1.94, 1.93, 1.91, 1.89, 1.87
    ]

    def test_bullish_bos_after_closing_above_the_last_swing_high(self) -> None:
        result = analyze_structure(_frame(self.BULLISH_BREAK), SETTINGS)
        assert result.bos == BOS_BULLISH
        assert result.last_swing_high is not None
        # A swing high is defined by the bar's *high*, so its price is the close
        # of the peak bar plus the fixture's wick.
        assert result.last_swing_high.price == pytest.approx(1.10 + DEFAULT_WICK)

    def test_bearish_bos_is_the_mirror(self) -> None:
        result = analyze_structure(_frame(self.BEARISH_BREAK), SETTINGS)
        assert result.bos == BOS_BEARISH
        assert result.last_swing_low is not None
        assert result.last_swing_low.price == pytest.approx(1.90 - DEFAULT_WICK)

    def test_no_bos_while_price_stays_inside_the_range(self) -> None:
        closes = [1.00, 1.02, 1.04, 1.06, 1.08, 1.09, 1.10, 1.09, 1.08, 1.07, 1.06, 1.07, 1.08]
        assert analyze_structure(_frame(closes), SETTINGS).bos is None

    def test_describe_mentions_the_break(self) -> None:
        assert "BOS" in analyze_structure(_frame(self.BULLISH_BREAK), SETTINGS).describe()
