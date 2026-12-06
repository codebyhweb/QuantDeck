"""Indicator engine tests.

Phase-2 requirements 10 and 45. These check three separate things:

* the maths is the *documented* maths (not merely plausible);
* unavailable values stay ``NaN``/``None`` instead of silently becoming ``0``;
* each series stays aligned with its candles, and no value depends on a bar that
  has not happened yet.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import pandas as pd
import pytest

from app.analysis.candles import frame_from_records
from app.analysis.indicators import (
    InsufficientDataError,
    IndicatorSnapshot,
    adx,
    atr,
    compute_indicators,
    ema,
    macd,
    rsi,
    true_range,
    volume_ratio,
)
from app.signals.settings import StrategySettings
from tests.conftest import MONDAY_MIDNIGHT, candles_from_closes, ramp

SERIES = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])


def frame_from_closes(closes: list[float], **kwargs) -> pd.DataFrame:
    return candles_from_closes(closes, start=kwargs.pop("start", MONDAY_MIDNIGHT), **kwargs)


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------
class TestEma:
    def test_warms_up_over_the_configured_period(self) -> None:
        # span=3 -> alpha = 2/(3+1) = 0.5. The first two values are NaN because a
        # 3-period average cannot exist before three bars do.
        result = ema(SERIES, 3)
        assert result.iloc[0] != result.iloc[0]  # NaN
        assert result.iloc[1] != result.iloc[1]  # NaN
        assert result.iloc[2] == pytest.approx(2.25)
        assert result.iloc[3] == pytest.approx(3.125)

    def test_stays_unavailable_when_history_is_short(self) -> None:
        # EMA200 from a 2-bar series must be None, not the recursive seed.
        assert ema(pd.Series([1.0, 2.0]), 200).isna().all()

    def test_is_independent_of_future_bars(self) -> None:
        # Requirement 43: appending bars must not change earlier values. If EMA
        # were computed with adjust=True this would still hold, but a
        # whole-series normalisation would not - hence the explicit check.
        short = ema(SERIES.iloc[:4], 3)
        long = ema(SERIES, 3)
        assert short.iloc[-1] == pytest.approx(long.iloc[3])

    def test_rejects_a_nonsense_period(self) -> None:
        with pytest.raises(ValueError, match="period"):
            ema(SERIES, 0)


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------
class TestRsi:
    def test_monotonic_rise_is_one_hundred(self) -> None:
        result = rsi(pd.Series([float(value) for value in range(1, 30)]), 14)
        assert result.iloc[-1] == pytest.approx(100.0)

    def test_monotonic_fall_is_zero(self) -> None:
        result = rsi(pd.Series([float(value) for value in range(30, 1, -1)]), 14)
        assert result.iloc[-1] == pytest.approx(0.0)

    def test_flat_series_is_fifty_not_one_hundred(self) -> None:
        # With no gains *and* no losses the textbook formula is 0/0. The engine
        # defines it as 50 ("no directional pressure"); returning 100 would claim
        # maximum bullish momentum from a series that never moved.
        result = rsi(pd.Series([1.0] * 40), 14)
        assert result.iloc[-1] == pytest.approx(50.0)

    def test_stays_inside_bounds_for_mixed_movement(self) -> None:
        closes = pd.Series([1.0 + 0.01 * math.sin(index / 2.0) for index in range(80)])
        result = rsi(closes, 14)
        final = result.iloc[-1]
        assert not math.isnan(final)
        assert 0.0 <= final <= 100.0

    def test_is_unavailable_rather_than_zero_with_short_history(self) -> None:
        result = rsi(pd.Series([1.0, 1.1, 1.2]), 14)
        assert result.isna().all()

    def test_reacts_to_the_latest_bar_only(self) -> None:
        base = [1.0] * 20 + [0.99, 0.98, 0.97, 0.96]
        falling = rsi(pd.Series(base), 14).iloc[-1]
        rising = rsi(pd.Series([1.0] * 20 + [1.01, 1.02, 1.03, 1.04]), 14).iloc[-1]
        assert falling < 50.0 < rising


# ---------------------------------------------------------------------------
# MACD
# ---------------------------------------------------------------------------
class TestMacd:
    def test_components_are_the_documented_combination(self) -> None:
        closes = pd.Series([100.0 + index * 0.5 for index in range(120)])
        result = macd(closes, fast=12, slow=26, signal=9)
        expected_macd = ema(closes, 12) - ema(closes, 26)
        assert result["macd"].iloc[-1] == pytest.approx(expected_macd.iloc[-1])
        assert result["macd_histogram"].iloc[-1] == pytest.approx(
            result["macd"].iloc[-1] - result["macd_signal"].iloc[-1]
        )

    def test_rejects_fast_slower_than_slow(self) -> None:
        with pytest.raises(ValueError, match="fast"):
            macd(SERIES, fast=26, slow=12)


# ---------------------------------------------------------------------------
# ATR
# ---------------------------------------------------------------------------
class TestAtr:
    def test_true_range_takes_the_largest_span(self) -> None:
        frame = pd.DataFrame(
            {
                "high": [10.0, 12.0, 11.0],
                "low": [9.0, 10.0, 8.0],
                "close": [9.5, 11.0, 9.0],
            }
        )
        result = true_range(frame)
        assert result.iloc[0] == pytest.approx(1.0)  # first bar: high - low
        # |12 - 9.5| = 2.5 beats the bar's own 12 - 10 = 2.0, which is exactly the
        # gap case true range exists to capture.
        assert result.iloc[1] == pytest.approx(2.5)
        assert result.iloc[2] == pytest.approx(3.0)  # 11 - 8 beats the closes

    def test_equals_the_constant_range_of_a_flat_market(self) -> None:
        frame = frame_from_closes([1.0] * 40, wick=0.0001)
        result = atr(frame, 14)
        assert result.iloc[-1] == pytest.approx(0.0002, rel=1e-6)

    def test_is_unavailable_with_too_few_bars(self) -> None:
        frame = frame_from_closes([1.0, 1.1, 1.2])
        assert atr(frame, 14).isna().all()


# ---------------------------------------------------------------------------
# ADX
# ---------------------------------------------------------------------------
class TestAdx:
    def test_uptrend_pushes_plus_di_above_minus_di(self) -> None:
        frame = frame_from_closes(ramp(120, start_value=1.0, step_value=0.001))
        result = adx(frame, 14)
        last = result.iloc[-1]
        assert last["plus_di"] > last["minus_di"]
        assert last["adx"] > 20.0

    def test_downtrend_pushes_minus_di_above_plus_di(self) -> None:
        frame = frame_from_closes(ramp(120, start_value=2.0, step_value=-0.001))
        result = adx(frame, 14)
        last = result.iloc[-1]
        assert last["minus_di"] > last["plus_di"]
        assert last["adx"] > 20.0

    def test_flat_market_reports_no_trend(self) -> None:
        # A zero ATR would make the DI ratios 0/0. The engine resolves that as
        # "no trend" rather than infinity, which is the truthful description.
        frame = frame_from_closes([1.0] * 60)
        result = adx(frame, 14)
        assert result["adx"].iloc[-1] == pytest.approx(0.0)
        assert result["plus_di"].iloc[-1] == pytest.approx(0.0)
        assert result["minus_di"].iloc[-1] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Volume
# ---------------------------------------------------------------------------
class TestVolumeRatio:
    def test_ratio_is_one_when_volume_never_changes(self) -> None:
        series = pd.Series([100.0] * 30)
        assert volume_ratio(series, 20).iloc[-1] == pytest.approx(1.0)

    def test_ratio_reflects_a_spike(self) -> None:
        series = pd.Series([100.0] * 25 + [400.0])
        assert volume_ratio(series, 20).iloc[-1] > 2.0


# ---------------------------------------------------------------------------
# Frame-level calculation
# ---------------------------------------------------------------------------
class TestComputeIndicators:
    def test_adds_every_configured_column_and_preserves_order(self) -> None:
        frame = frame_from_closes(ramp(320, start_value=1.0, step_value=0.0002))
        settings = StrategySettings()
        result = compute_indicators(frame, settings)

        for column in ("ema_fast", "ema_slow", "ema_long", "rsi", "macd", "adx", "atr"):
            assert column in result.columns
        # Order and index must be untouched, or every value would be one bar out.
        assert list(result["timestamp"]) == list(frame["timestamp"])
        assert len(result) == len(frame)
        assert result.index.equals(frame.index)

    def test_values_line_up_with_their_candle(self) -> None:
        frame = frame_from_closes(ramp(60, start_value=1.0, step_value=0.001))
        settings = StrategySettings()
        result = compute_indicators(frame, settings)

        # EMA of the last bar must be the EMA computed over the closes up to and
        # including that bar - not shifted by one.
        manual = ema(frame["close"], settings.ema_fast).iloc[-1]
        assert result["ema_fast"].iloc[-1] == pytest.approx(manual)

    def test_rejects_a_frame_missing_columns(self) -> None:
        frame = frame_from_closes([1.0, 1.1, 1.2]).drop(columns=["low"])
        with pytest.raises(ValueError, match="missing required column"):
            compute_indicators(frame, StrategySettings())

    def test_rejects_an_empty_frame(self) -> None:
        empty = frame_from_records([])
        with pytest.raises(InsufficientDataError):
            compute_indicators(empty, StrategySettings())

    def test_atr_percent_is_relative_to_price(self) -> None:
        frame = frame_from_closes([1.0] * 40, wick=0.0001)
        result = compute_indicators(frame, StrategySettings())
        # ATR 0.0002 on a price of 1.0 is 0.02%.
        assert result["atr_percent"].iloc[-1] == pytest.approx(0.02, rel=1e-3)


class TestIndicatorSnapshot:
    def test_unavailable_values_become_none_not_zero(self) -> None:
        # The whole point of the snapshot: "not measured" must be distinguishable
        # from "measured as zero" (requirement 10).
        frame = frame_from_closes([1.0, 1.1, 1.2])
        result = compute_indicators(frame, StrategySettings())
        snapshot = IndicatorSnapshot.from_row(result.iloc[-1])

        assert snapshot.ema_fast is None
        assert snapshot.ema_long is None
        assert snapshot.rsi is None
        assert snapshot.atr is None
        assert snapshot.adx is None
        assert snapshot.macd_histogram is None
        # The candle itself is always known.
        assert snapshot.close == pytest.approx(1.2)
        assert snapshot.timestamp == MONDAY_MIDNIGHT + timedelta(minutes=30)

    def test_describes_the_ema_stack(self) -> None:
        frame = frame_from_closes(ramp(320, start_value=1.0, step_value=0.0002))
        result = compute_indicators(frame, StrategySettings())
        snapshot = IndicatorSnapshot.from_row(result.iloc[-1])
        assert snapshot.ema_stack == "fast > slow > long"

    def test_stack_unknown_when_history_is_short(self) -> None:
        frame = frame_from_closes([1.0, 1.1])
        result = compute_indicators(frame, StrategySettings())
        # EMA_long needs 200 bars, so a 2-bar series cannot describe a stack.
        assert IndicatorSnapshot.from_row(result.iloc[-1]).ema_stack == "unknown"

    def test_snapshot_timestamp_is_a_datetime(self) -> None:
        frame = frame_from_closes(ramp(10, start_value=1.0, step_value=0.001))
        result = compute_indicators(frame, StrategySettings())
        snapshot = IndicatorSnapshot.from_row(result.iloc[-1])
        assert isinstance(snapshot.timestamp, datetime)
        assert snapshot.timestamp == MONDAY_MIDNIGHT + timedelta(minutes=15 * 9)
