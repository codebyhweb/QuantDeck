"""Adversarial QA: attempts to break the Phase 2 engine rather than confirm it.

Written for the Phase-2 QA audit. Every test here tries to falsify a specific
property that Phase 3 depends on:

* that no future candle can influence a decision (poisoned data);
* that the indicators match an *independently written* reference implementation;
* that indicator values do not depend on how much history happened to be loaded;
* that a signal for a past candle can be reproduced later, unchanged;
* that unavailable values are refused rather than treated as zero;
* that configuration is actually respected.

The reference implementations below are deliberately written as plain Python
loops with no pandas, so a shared bug in a vectorised helper cannot make both
sides agree.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import pandas as pd
import pytest

from app.analysis.candles import candle_close_time, frame_from_records
from app.analysis.context import build_context
from app.analysis.indicators import (
    adx,
    atr,
    compute_indicators,
    ema,
    macd,
    rsi,
    true_range,
)
from app.database.connection import Database
from app.database.repositories import Repositories
from app.database.schema import create_schema
from app.signals.models import DIRECTION_LONG, DIRECTION_SHORT
from app.signals.risk import build_risk_plan
from app.signals.settings import StrategySettings
from app.signals.strategy import TrendPullbackV1
from app.timeutils import UTC
from tests.conftest import (
    SCENARIO_NOW,
    candles_from_closes,
    make_config,
    scenario_context,
    scenario_frames,
    series_ending_at,
)

SETTINGS = StrategySettings()
STRATEGY = TrendPullbackV1(settings=SETTINGS)


# ---------------------------------------------------------------------------
# Independent reference implementations (no pandas, no shared helpers)
# ---------------------------------------------------------------------------
def ref_ema(values: list[float], period: int) -> list[float | None]:
    """Recursive EMA, alpha = 2/(period+1), undefined for the first period-1 bars."""
    alpha = 2.0 / (period + 1.0)
    out: list[float | None] = []
    current: float | None = None
    for index, value in enumerate(values):
        current = value if current is None else alpha * value + (1 - alpha) * current
        out.append(current if index >= period - 1 else None)
    return out


def ref_wilder(values: list[float | None], period: int) -> list[float | None]:
    """Wilder's recursive average over the *defined* values only.

    Undefined inputs are skipped rather than counted, which matters: RSI's input
    series starts with a ``None`` (there is no change before the first bar), and
    counting that as an observation would define RSI one bar early.
    """
    out: list[float | None] = []
    current: float | None = None
    defined = 0
    for value in values:
        if value is not None:
            current = value if current is None else current + (value - current) / period
            defined += 1
        out.append(current if defined >= period else None)
    return out


def ref_rsi(closes: list[float], period: int) -> list[float | None]:
    gains: list[float | None] = [None]
    losses: list[float | None] = [None]
    for index in range(1, len(closes)):
        change = closes[index] - closes[index - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))

    avg_gain = ref_wilder(gains, period)
    avg_loss = ref_wilder(losses, period)
    out: list[float | None] = []
    for gain, loss in zip(avg_gain, avg_loss):
        if gain is None or loss is None:
            out.append(None)
        elif loss == 0 and gain == 0:
            out.append(50.0)
        elif loss == 0:
            out.append(100.0)
        else:
            out.append(100.0 - 100.0 / (1.0 + gain / loss))
    return out


def ref_true_range(highs: list[float], lows: list[float], closes: list[float]) -> list[float]:
    out: list[float] = []
    for index in range(len(highs)):
        if index == 0:
            out.append(highs[0] - lows[0])
        else:
            out.append(
                max(
                    highs[index] - lows[index],
                    abs(highs[index] - closes[index - 1]),
                    abs(lows[index] - closes[index - 1]),
                )
            )
    return out


def ref_atr(highs: list[float], lows: list[float], closes: list[float], period: int):
    return ref_wilder(ref_true_range(highs, lows, closes), period)


def ref_adx(
    highs: list[float], lows: list[float], closes: list[float], period: int
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Independent Wilder ADX, written bar by bar."""
    plus_dm: list[float] = [0.0]
    minus_dm: list[float] = [0.0]
    for index in range(1, len(highs)):
        up = highs[index] - highs[index - 1]
        down = lows[index - 1] - lows[index]
        plus_dm.append(up if (up > down and up > 0) else 0.0)
        minus_dm.append(down if (down > up and down > 0) else 0.0)

    ranges = ref_true_range(highs, lows, closes)
    smoothed_range = ref_wilder(ranges, period)
    smoothed_plus = ref_wilder(plus_dm, period)
    smoothed_minus = ref_wilder(minus_dm, period)

    plus_di: list[float | None] = []
    minus_di: list[float | None] = []
    dx: list[float | None] = []
    for index in range(len(ranges)):
        average = smoothed_range[index]
        if average is None or average <= 0:
            plus_di.append(None if average is None else 0.0)
            minus_di.append(None if average is None else 0.0)
            dx.append(None)
            continue
        plus = 100.0 * (smoothed_plus[index] or 0.0) / average
        minus = 100.0 * (smoothed_minus[index] or 0.0) / average
        plus_di.append(plus)
        minus_di.append(minus)
        total = plus + minus
        dx.append(100.0 * abs(plus - minus) / total if total > 0 else 0.0)

    # Wilder smoothing of DX, skipping the undefined leading values.
    adx_out: list[float | None] = [None] * len(dx)
    defined_from = next((i for i, value in enumerate(dx) if value is not None), None)
    if defined_from is not None:
        current: float | None = None
        count = 0
        for index in range(defined_from, len(dx)):
            value = dx[index]
            if value is None:
                continue
            count += 1
            current = value if current is None else current + (value - current) / period
            if count >= period:
                adx_out[index] = current
    return plus_di, minus_di, adx_out


def _values(series) -> list[float]:
    return [float(value) for value in series.dropna().tolist()]


def _compare(actual, expected, *, label: str, tol: float = 1e-9) -> None:
    """Assert two series agree wherever both are defined."""
    for index, (got, want) in enumerate(zip(actual, expected)):
        if want is None:
            assert got is None or math.isnan(got), f"{label}[{index}] should be undefined"
            continue
        assert got is not None and not math.isnan(got), f"{label}[{index}] unexpectedly undefined"
        assert abs(got - want) < tol, f"{label}[{index}]: {got} != {want}"


#: A deterministic, oscillating, drifting series - the same shape real data has,
#: so every indicator is genuinely exercised rather than sitting on a flat line.
SAMPLE = [1.1000 + index * 0.00007 + 0.0012 * math.sin(index / 5.0) for index in range(400)]


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    return candles_from_closes(SAMPLE, start=datetime(2026, 1, 1, tzinfo=UTC))


# ---------------------------------------------------------------------------
# CRITICAL: future-candle poison
# ---------------------------------------------------------------------------
class TestFutureCandlePoison:
    """Requirements 45/46: changing only future candles must change nothing."""

    @staticmethod
    def _poisoned(frame: pd.DataFrame, timeframe: str, moment: datetime, factor: float) -> pd.DataFrame:
        """Multiply every bar that had NOT closed by *moment* by *factor*.

        These are exactly the bars the engine is required to ignore, so any change
        in the output means future data reached a decision.
        """
        records = frame.to_dict("records")
        poisoned = []
        for record in records:
            timestamp = pd.Timestamp(record["timestamp"]).to_pydatetime()
            if candle_close_time(timestamp, timeframe) > moment:
                record = dict(record)
                for column in ("open", "high", "low", "close"):
                    record[column] = float(record[column]) * factor
                record["tick_volume"] = int(record["tick_volume"] * factor)
            poisoned.append(record)
        return frame_from_records(poisoned)

    @pytest.mark.parametrize("factor", [100.0, 0.01, 1e6])
    def test_signal_is_identical_after_poisoning_every_future_candle(self, factor: float) -> None:
        baseline = STRATEGY.evaluate(scenario_context(1))

        frames = scenario_frames(1)
        moment = baseline.candle_timestamp + timedelta(minutes=15)
        poisoned = {
            timeframe: self._poisoned(frame, timeframe, moment, factor)
            for timeframe, frame in frames.items()
        }
        after = STRATEGY.evaluate(build_context("EURUSD", poisoned, SETTINGS, SCENARIO_NOW))

        assert after.signal_type == baseline.signal_type
        assert after.score == baseline.score
        assert after.explanation_lines == baseline.explanation_lines
        assert dict(after.context_snapshot) == dict(baseline.context_snapshot)

    def test_candle_ohlc_used_are_not_from_a_future_bar(self) -> None:
        decision = STRATEGY.evaluate(scenario_context(1))
        candle = decision.context_snapshot["timeframes"]["M15"]["candle"]
        assert candle["timestamp"] == "2026-10-08 10:15:00"
        assert candle["close"] == pytest.approx(1.12200, abs=1e-6)


class TestIndicatorLookAhead:
    """Requirement 13: appending bars must not change earlier values."""

    @pytest.mark.parametrize("period", [20, 50, 200])
    def test_ema_values_are_unchanged_by_future_bars(self, sample_frame, period: int) -> None:
        cut = 300
        before = ema(sample_frame["close"].iloc[:cut], period)
        extended = ema(sample_frame["close"], period)
        for index in range(cut):
            if math.isnan(before.iloc[index]):
                continue
            assert extended.iloc[index] == pytest.approx(before.iloc[index], abs=1e-12)

    def test_rsi_is_unchanged_by_future_bars(self, sample_frame) -> None:
        cut = 300
        before = rsi(sample_frame["close"].iloc[:cut], 14)
        after = rsi(sample_frame["close"], 14)
        assert after.iloc[cut - 1] == pytest.approx(before.iloc[cut - 1], abs=1e-12)

    def test_macd_is_unchanged_by_future_bars(self, sample_frame) -> None:
        cut = 300
        before = macd(sample_frame["close"].iloc[:cut], fast=12, slow=26, signal=9)
        after = macd(sample_frame["close"], fast=12, slow=26, signal=9)
        for column in ("macd", "macd_signal", "macd_histogram"):
            assert after[column].iloc[cut - 1] == pytest.approx(before[column].iloc[cut - 1], abs=1e-12)

    def test_atr_is_unchanged_by_future_bars(self, sample_frame) -> None:
        cut = 300
        before = atr(sample_frame.iloc[:cut], 14)
        after = atr(sample_frame, 14)
        assert after.iloc[cut - 1] == pytest.approx(before.iloc[cut - 1], abs=1e-12)

    def test_adx_is_unchanged_by_future_bars(self, sample_frame) -> None:
        cut = 300
        before = adx(sample_frame.iloc[:cut], 14)
        after = adx(sample_frame, 14)
        for column in ("adx", "plus_di", "minus_di"):
            assert after[column].iloc[cut - 1] == pytest.approx(before[column].iloc[cut - 1], abs=1e-12)

    def test_every_computed_column_is_unchanged_by_future_bars(self, sample_frame) -> None:
        cut = 320
        before = compute_indicators(sample_frame.iloc[:cut].reset_index(drop=True), SETTINGS)
        after = compute_indicators(sample_frame, SETTINGS)
        for column in (
            "ema_fast",
            "ema_slow",
            "ema_long",
            "rsi",
            "macd",
            "macd_signal",
            "macd_histogram",
            "atr",
            "adx",
            "plus_di",
            "minus_di",
            "volume_ratio",
            "atr_percent",
        ):
            want = before[column].iloc[-1]
            got = after[column].iloc[cut - 1]
            if isinstance(want, float) and math.isnan(want):
                continue
            assert got == pytest.approx(want, abs=1e-12), f"{column} leaked future data"


# ---------------------------------------------------------------------------
# Independent verification of every indicator
# ---------------------------------------------------------------------------
class TestIndependentIndicatorVerification:
    @pytest.mark.parametrize("period", [12, 20, 26, 50, 200])
    def test_ema_matches_an_independent_recursion(self, period: int) -> None:
        actual = ema(pd.Series(SAMPLE), period).tolist()
        expected = ref_ema(SAMPLE, period)
        _compare(actual, expected, label=f"ema{period}")

    def test_rsi_matches_an_independent_recursion(self) -> None:
        actual = rsi(pd.Series(SAMPLE), 14).tolist()
        expected = ref_rsi(SAMPLE, 14)
        _compare(actual, expected, label="rsi14")

    def test_macd_matches_an_independent_construction(self) -> None:
        frame = macd(pd.Series(SAMPLE), fast=12, slow=26, signal=9)
        fast = ref_ema(SAMPLE, 12)
        slow = ref_ema(SAMPLE, 26)
        line = [(a - b) if (a is not None and b is not None) else None for a, b in zip(fast, slow)]

        # The signal line is an EMA of the MACD line, which itself warms up, so the
        # reference must smooth only the defined part.
        defined_from = next(index for index, value in enumerate(line) if value is not None)
        signal_values = ref_ema([value for value in line[defined_from:]], 9)  # type: ignore[arg-type]
        signal: list[float | None] = [None] * defined_from + signal_values

        _compare(frame["macd"].tolist(), line, label="macd")
        _compare(frame["macd_signal"].tolist(), signal, label="macd_signal")
        _compare(
            frame["macd_histogram"].tolist(),
            [
                (a - b) if (a is not None and b is not None) else None
                for a, b in zip(line, signal)
            ],
            label="macd_histogram",
        )

    def test_true_range_matches_an_independent_loop(self, sample_frame) -> None:
        highs = sample_frame["high"].tolist()
        lows = sample_frame["low"].tolist()
        closes = sample_frame["close"].tolist()
        _compare(
            true_range(sample_frame).tolist(),
            ref_true_range(highs, lows, closes),
            label="true_range",
        )

    def test_atr_matches_an_independent_loop(self, sample_frame) -> None:
        highs = sample_frame["high"].tolist()
        lows = sample_frame["low"].tolist()
        closes = sample_frame["close"].tolist()
        _compare(atr(sample_frame, 14).tolist(), ref_atr(highs, lows, closes, 14), label="atr14")

    def test_adx_matches_an_independent_loop(self, sample_frame) -> None:
        highs = sample_frame["high"].tolist()
        lows = sample_frame["low"].tolist()
        closes = sample_frame["close"].tolist()
        actual = adx(sample_frame, 14)
        plus, minus, value = ref_adx(highs, lows, closes, 14)

        _compare(actual["plus_di"].tolist(), plus, label="plus_di", tol=1e-8)
        _compare(actual["minus_di"].tolist(), minus, label="minus_di", tol=1e-8)
        _compare(actual["adx"].tolist(), value, label="adx", tol=1e-8)

    def test_adx_never_exceeds_one_hundred(self, sample_frame) -> None:
        result = adx(sample_frame, 14).dropna()
        assert result["adx"].between(0.0, 100.0).all()
        assert result["plus_di"].between(0.0, 100.0).all()
        assert result["minus_di"].between(0.0, 100.0).all()

    def test_true_range_on_a_gap_uses_the_previous_close(self) -> None:
        frame = pd.DataFrame(
            {"high": [100.0, 120.0], "low": [99.0, 118.0], "close": [99.5, 119.0]}
        )
        # A gap up: |120 - 99.5| = 20.5 beats the bar's own 2.0.
        assert true_range(frame).iloc[1] == pytest.approx(20.5)


# ---------------------------------------------------------------------------
# Multi-timeframe leakage
# ---------------------------------------------------------------------------
class TestMultiTimeframeLeakage:
    def test_no_timeframe_uses_a_bar_that_had_not_closed(self) -> None:
        context = scenario_context(1)
        moment = context.signal_moment
        for timeframe, analysis in (
            (context.entry.timeframe, context.entry),
            *((item.timeframe, item) for item in context.contexts),
        ):
            last_open = analysis.last_timestamp
            assert last_open is not None
            closed_at = candle_close_time(last_open, timeframe)
            assert closed_at <= moment, (
                f"{timeframe} used a bar closing at {closed_at}, after the signal moment {moment}"
            )

    def test_the_h4_bar_covering_the_signal_moment_is_excluded(self) -> None:
        context = scenario_context(1)
        h4 = context.by_timeframe("H4")
        assert h4 is not None
        # Bars in the fixture are 4 hours apart and the signal moment is 10:30, so
        # the newest bar that may be used is the one opening at 04:00.
        assert h4.last_timestamp == datetime(2026, 10, 8, 4, 0, tzinfo=UTC)

    def test_alignment_is_read_from_the_configured_timeframes(self) -> None:
        bullish = scenario_context(1)
        assert bullish.trend_label("H4") == "strong_bullish"
        assert bullish.trend_label("H1") == "strong_bullish"
        assert bullish.entry_trend == "strong_bullish"

    def test_conflicting_timeframes_are_detected(self) -> None:
        frames = scenario_frames(1)
        frames["H1"] = scenario_frames(-1)["H1"]
        context = build_context("EURUSD", frames, SETTINGS, SCENARIO_NOW)

        assert context.trend_label("H4") == "strong_bullish"
        assert context.trend_label("H1") == "strong_bearish"
        decision = STRATEGY.evaluate(context)
        assert decision.signal_type == "WAIT"


# ---------------------------------------------------------------------------
# Degenerate inputs
# ---------------------------------------------------------------------------
class TestDegenerateInputs:
    def test_zero_candles_gives_a_clean_error(self) -> None:
        from app.analysis.indicators import InsufficientDataError

        with pytest.raises(InsufficientDataError, match="no closed candle"):
            build_context("EURUSD", scenario_frames(1), SETTINGS, SCENARIO_NOW - timedelta(days=400))

    def test_one_candle_produces_wait_not_a_crash(self) -> None:
        frames = {
            timeframe: frame.tail(1).reset_index(drop=True)
            for timeframe, frame in scenario_frames(1).items()
        }
        context = build_context("EURUSD", frames, SETTINGS, SCENARIO_NOW)
        decision = STRATEGY.evaluate(context)

        assert decision.signal_type == "WAIT"
        assert context.problems
        # No unavailable indicator may be silently read as zero.
        assert context.entry.snapshot.ema_long is None
        assert context.entry.snapshot.adx is None

    def test_partial_indicators_refuse_rather_than_default_to_zero(self) -> None:
        frames = scenario_frames(1)
        # 20 bars: EMA20 and RSI14 exist; EMA200 and ADX do not (ADX needs ATR
        # plus a second Wilder pass over DX, so it warms up later than RSI).
        frames["M15"] = frames["M15"].tail(20).reset_index(drop=True)
        context = build_context("EURUSD", frames, SETTINGS, SCENARIO_NOW)
        snapshot = context.entry.snapshot

        assert snapshot.ema_fast is not None
        assert snapshot.ema_long is None
        assert snapshot.adx is None
        assert STRATEGY.evaluate(context).signal_type == "WAIT"

    def test_a_flat_market_reports_no_trend_rather_than_unknown(self) -> None:
        # A market with literally no range: high == low == close, so ATR is exactly
        # zero. ADX must say "no trend" (0) rather than "unknown" (NaN), and the
        # distinction is asserted here because it is easy to conflate the two.
        frame = candles_from_closes(
            [1.1] * 320, start=datetime(2026, 1, 1, tzinfo=UTC), wick=0.0
        )
        enriched = compute_indicators(frame, SETTINGS)

        assert enriched["atr"].iloc[-1] == pytest.approx(0.0)
        assert enriched["adx"].iloc[-1] == pytest.approx(0.0)
        assert enriched["plus_di"].iloc[-1] == pytest.approx(0.0)
        assert enriched["minus_di"].iloc[-1] == pytest.approx(0.0)

    def test_insufficient_history_still_reports_unknown_not_zero(self) -> None:
        # The other half of the same distinction: with too little history the ATR
        # itself is undefined, and ADX must stay NaN rather than becoming 0.
        frame = candles_from_closes([1.1 + i * 0.0001 for i in range(8)], start=datetime(2026, 1, 1, tzinfo=UTC))
        enriched = compute_indicators(frame, SETTINGS)
        assert math.isnan(enriched["atr"].iloc[-1])
        assert math.isnan(enriched["adx"].iloc[-1])


class TestAtrEdgeCases:
    @pytest.mark.parametrize("value", [None, 0.0, -1.0, float("nan"), float("inf"), float("-inf")])
    def test_unusable_atr_never_produces_a_valid_plan(self, value: float | None) -> None:
        # NaN and infinity are the interesting cases: ``nan <= 0`` is False and
        # ``inf`` is positive, so a naive guard lets both through and the plan then
        # claims valid=True with NaN or infinite prices. Regression guard for the
        # defect the Phase-2 audit found.
        plan = build_risk_plan(
            direction=DIRECTION_LONG, entry=1.1, atr=value, settings=SETTINGS
        )
        assert plan.valid is False
        assert plan.reason
        # An invalid plan must not carry plausible-looking levels either.
        assert math.isnan(plan.stop_loss) or plan.stop_loss == 0.0

    def test_a_huge_atr_still_produces_a_coherent_plan(self) -> None:
        plan = build_risk_plan(direction=DIRECTION_LONG, entry=1.1, atr=1.0, settings=SETTINGS)
        assert plan.valid
        assert plan.stop_loss < plan.reference_entry < plan.take_profit

    def test_a_non_finite_entry_price_is_refused(self) -> None:
        for entry in (float("nan"), float("inf"), 0.0, -1.0):
            plan = build_risk_plan(
                direction=DIRECTION_LONG, entry=entry, atr=0.001, settings=SETTINGS
            )
            assert plan.valid is False, f"entry {entry!r} produced a valid plan"


# ---------------------------------------------------------------------------
# The spread filter (requirement 29/33) - off by default, so it needs testing
# ---------------------------------------------------------------------------
class TestSpreadFilter:
    def _evaluate(self, spread_points: float, maximum: float):
        settings = StrategySettings(max_spread_points=maximum)
        frames = scenario_frames(1)
        records = frames["M15"].to_dict("records")
        for record in records:
            record["spread"] = spread_points
        frames["M15"] = frame_from_records(records)
        context = build_context("EURUSD", frames, settings, SCENARIO_NOW)
        return TrendPullbackV1(settings=settings).evaluate(context)

    def test_spread_below_the_maximum_is_allowed(self) -> None:
        decision = self._evaluate(5.0, 10.0)
        assert decision.signal_type in ("BUY", "WAIT")
        check = next(c for c in decision.evaluation.checks if c.name == "spread")
        assert check.ok is True

    def test_spread_exactly_at_the_maximum_is_allowed(self) -> None:
        # The boundary is inclusive: the cap is "no worse than this".
        decision = self._evaluate(10.0, 10.0)
        check = next(c for c in decision.evaluation.checks if c.name == "spread")
        assert check.ok is True

    def test_spread_above_the_maximum_forces_wait(self) -> None:
        decision = self._evaluate(25.0, 10.0)
        assert decision.signal_type == "WAIT"
        check = next(c for c in decision.evaluation.checks if c.name == "spread")
        assert check.ok is False
        assert check.hard is True
        assert "spread too high" in check.detail

    def test_no_maximum_means_the_filter_is_inactive_and_says_so(self) -> None:
        decision = STRATEGY.evaluate(scenario_context(1))
        check = next(c for c in decision.evaluation.checks if c.name == "spread")
        assert check.ok is True
        assert check.hard is False
        assert "inactive" in check.detail


# ---------------------------------------------------------------------------
# Configuration must be respected
# ---------------------------------------------------------------------------
class TestConfigurationRespect:
    def test_min_signal_score_controls_the_decision(self) -> None:
        context = scenario_context(1)
        assert TrendPullbackV1(settings=StrategySettings()).evaluate(context).signal_type == "BUY"

        for threshold in (99.0, 100.0):
            strict = TrendPullbackV1(settings=StrategySettings(min_signal_score=threshold))
            assert strict.evaluate(context).signal_type == "WAIT"

    def test_atr_stop_multiplier_changes_the_stop(self) -> None:
        entry, atr_value = 1.1000, 0.0010
        one = build_risk_plan(
            direction=DIRECTION_LONG, entry=entry, atr=atr_value,
            settings=StrategySettings(atr_stop_multiplier=1.0),
        )
        three = build_risk_plan(
            direction=DIRECTION_LONG, entry=entry, atr=atr_value,
            settings=StrategySettings(atr_stop_multiplier=3.0),
        )
        assert three.risk == pytest.approx(one.risk * 3)

    def test_min_risk_reward_changes_the_target(self) -> None:
        for ratio in (1.0, 2.0, 3.0):
            plan = build_risk_plan(
                direction=DIRECTION_LONG, entry=1.1, atr=0.001,
                settings=StrategySettings(min_risk_reward=ratio),
            )
            assert plan.risk_reward == pytest.approx(ratio)

    def test_halving_a_weight_halves_its_contribution(self) -> None:
        from app.signals.scoring import score_candidate

        context = scenario_context(1)
        full = score_candidate(context, DIRECTION_LONG, None, SETTINGS)
        halved = score_candidate(
            context,
            DIRECTION_LONG,
            None,
            StrategySettings(
                weights=type(SETTINGS.weights)(
                    h4_alignment=7.5, h1_alignment=15, m15_trend=15, pullback=10,
                    momentum=15, structure=10, levels=10, volatility=5, risk_reward=5,
                )
            ),
        )
        full_h4 = next(c for c in full.components if c.name == "h4_alignment")
        half_h4 = next(c for c in halved.components if c.name == "h4_alignment")
        assert half_h4.points == pytest.approx(full_h4.points / 2)

    def test_swing_settings_change_swing_detection(self) -> None:
        from app.analysis.structure import find_swings

        frame = candles_from_closes(SAMPLE[:120], start=datetime(2026, 1, 1, tzinfo=UTC))
        wide = find_swings(frame, 5, 5)
        narrow = find_swings(frame, 1, 1)
        assert len(narrow) >= len(wide)

    def test_the_signal_records_the_strategy_identity_and_settings(self) -> None:
        decision = STRATEGY.evaluate(scenario_context(1))
        assert decision.strategy_name == SETTINGS.strategy_name
        assert decision.strategy_version == SETTINGS.strategy_version
        recorded = decision.context_snapshot["strategy"]["settings"]
        assert recorded["min_risk_reward"] == SETTINGS.min_risk_reward
        assert recorded["weights"]["h4_alignment"] == SETTINGS.weights.h4_alignment


# ---------------------------------------------------------------------------
# Determinism and reproducibility
# ---------------------------------------------------------------------------
class TestDeterminism:
    def test_ten_evaluations_of_one_snapshot_are_identical(self) -> None:
        context = scenario_context(1)
        decisions = [STRATEGY.evaluate(context) for _ in range(10)]

        first = decisions[0]
        for other in decisions[1:]:
            assert other.signal_type == first.signal_type
            assert other.score == first.score
            assert other.explanation_lines == first.explanation_lines
            assert dict(other.context_snapshot) == dict(first.context_snapshot)
            assert other.plan is not None and first.plan is not None
            assert other.plan.stop_loss == first.plan.stop_loss
            assert other.plan.take_profit == first.plan.take_profit
            assert other.plan.risk_reward == first.plan.risk_reward

    def test_the_engine_result_does_not_depend_on_frame_row_order(self) -> None:
        # A shuffled-but-resorted frame must give the same answer; if it does not,
        # something is reading position rather than timestamp.
        frames = scenario_frames(1)
        shuffled = {
            timeframe: frame_from_records(
                list(reversed(frame.to_dict("records")))
            )
            for timeframe, frame in frames.items()
        }
        baseline = STRATEGY.evaluate(scenario_context(1))
        after = STRATEGY.evaluate(build_context("EURUSD", shuffled, SETTINGS, SCENARIO_NOW))
        assert after.score == baseline.score
        assert after.signal_type == baseline.signal_type


# ---------------------------------------------------------------------------
# Database consistency (requirement 36 / 61)
# ---------------------------------------------------------------------------
def _seed_and_store(tmp_path, direction: int = 1):
    from app.services.signal_service import SignalService

    config = make_config(tmp_path, SYMBOLS="EURUSD")
    db = Database(config.database_path)
    db.connect()
    create_schema(db)
    repos = Repositories.create(db)
    for timeframe, frame in scenario_frames(direction).items():
        repos.candles.upsert_many("EURUSD", timeframe, frame.to_dict("records"))
    service = SignalService(config, config.signal, repos)
    return config, db, repos, service


class TestDatabaseConsistency:
    def test_stored_signals_satisfy_every_invariant(self, tmp_path) -> None:
        os_environ = pytest.MonkeyPatch()
        os_environ.setenv("STORE_WAIT_SIGNALS", "true")
        try:
            config, db, repos, service = _seed_and_store(tmp_path, 1)
            try:
                for _ in range(3):
                    service.analyse("EURUSD", now=SCENARIO_NOW)

                checks = {
                    "rows": "SELECT COUNT(*) FROM signals",
                    "null uuid": "SELECT COUNT(*) FROM signals WHERE uuid IS NULL",
                    "null candle": "SELECT COUNT(*) FROM signals WHERE candle_timestamp IS NULL",
                    "null explanation": "SELECT COUNT(*) FROM signals WHERE explanation IS NULL",
                    "null context": "SELECT COUNT(*) FROM signals WHERE context_json IS NULL",
                    "bad type": "SELECT COUNT(*) FROM signals WHERE signal_type NOT IN ('BUY','SELL','WAIT')",
                    "bad score": "SELECT COUNT(*) FROM signals WHERE signal_score < 0 OR signal_score > 100",
                    "bad status": "SELECT COUNT(*) FROM signals WHERE status NOT IN "
                    "('GENERATED','TRACKING','COMPLETED','EXPIRED')",
                    "duplicates": "SELECT COUNT(*) FROM (SELECT 1 FROM signals GROUP BY symbol, "
                    "timeframe, strategy_name, candle_timestamp HAVING COUNT(*) > 1)",
                    "nonpositive prices": "SELECT COUNT(*) FROM signals WHERE "
                    "reference_entry_price <= 0 OR stop_loss <= 0 OR take_profit <= 0",
                    "negative rr": "SELECT COUNT(*) FROM signals WHERE risk_reward_ratio < 0",
                    "buy with stop above entry": "SELECT COUNT(*) FROM signals WHERE "
                    "signal_type = 'BUY' AND stop_loss >= reference_entry_price",
                    "buy with target below entry": "SELECT COUNT(*) FROM signals WHERE "
                    "signal_type = 'BUY' AND take_profit <= reference_entry_price",
                    "sell with stop below entry": "SELECT COUNT(*) FROM signals WHERE "
                    "signal_type = 'SELL' AND stop_loss <= reference_entry_price",
                    "sell with target above entry": "SELECT COUNT(*) FROM signals WHERE "
                    "signal_type = 'SELL' AND take_profit >= reference_entry_price",
                }
                problems = {name: db.scalar(sql, default=-1) for name, sql in checks.items()}

                assert problems["rows"] == 1, "a repeated analysis must not add rows"
                for name, count in problems.items():
                    if name == "rows":
                        continue
                    assert count == 0, f"database invariant violated: {name} = {count}"
            finally:
                db.close()
        finally:
            os_environ.undo()

    def test_actionable_signals_have_ordered_levels(self, tmp_path) -> None:
        config, db, repos, service = _seed_and_store(tmp_path, 1)
        try:
            outcome = service.analyse("EURUSD", now=SCENARIO_NOW)
            assert outcome.decision is not None
            assert outcome.decision.signal_type == "BUY"
            plan = outcome.decision.plan
            assert plan is not None and plan.valid
            assert plan.stop_loss < plan.reference_entry < plan.take_profit
        finally:
            db.close()

    def test_a_second_analysis_of_the_same_candle_is_byte_identical(self, tmp_path) -> None:
        config, db, repos, service = _seed_and_store(tmp_path, 1)
        try:
            first = service.analyse("EURUSD", now=SCENARIO_NOW)
            rows_before = [dict(row) for row in repos.signals.recent(limit=5)]
            second = service.analyse("EURUSD", now=SCENARIO_NOW)
            rows_after = [dict(row) for row in repos.signals.recent(limit=5)]

            assert first.decision is not None and second.decision is not None
            assert first.decision.score == second.decision.score
            assert rows_before == rows_after
        finally:
            db.close()


# ---------------------------------------------------------------------------
# Immutability and re-analysis of a past candle
# ---------------------------------------------------------------------------
class TestPastCandleReproduction:
    """A stored signal must remain explainable *and* reproducible later."""

    def test_the_stored_snapshot_is_unchanged_after_new_candles_arrive(self, tmp_path) -> None:
        config, db, repos, service = _seed_and_store(tmp_path, 1)
        try:
            first = service.analyse("EURUSD", now=SCENARIO_NOW)
            stored_before = dict(repos.signals.recent(limit=1)[0])

            # More candles arrive, as they would in live operation.
            extra = candles_from_closes(
                [1.1230 + index * 0.0002 for index in range(400)],
                start=datetime(2026, 10, 8, 10, 30, tzinfo=UTC),
            )
            repos.candles.upsert_many("EURUSD", "M15", extra.to_dict("records"))

            stored_after = dict(repos.signals.recent(limit=1)[0])
            assert stored_after == stored_before, "a stored signal must never change"
            assert first.decision is not None
        finally:
            db.close()

    def test_the_same_past_candle_can_be_re_analysed_with_identical_results(self, tmp_path) -> None:
        # This is the property Phase 3 depends on: replaying candle X later must
        # reproduce exactly what was decided at X.
        config, db, repos, service = _seed_and_store(tmp_path, 1)
        try:
            first = service.analyse("EURUSD", now=SCENARIO_NOW)
            assert first.decision is not None

            extra = candles_from_closes(
                [1.1230 + index * 0.0002 for index in range(400)],
                start=datetime(2026, 10, 8, 10, 30, tzinfo=UTC),
            )
            repos.candles.upsert_many("EURUSD", "M15", extra.to_dict("records"))

            again = service.analyse("EURUSD", now=SCENARIO_NOW)
            assert again.decision is not None, f"re-analysis failed: {again.error}"

            assert again.decision.signal_type == first.decision.signal_type
            assert again.decision.score == first.decision.score
            assert again.decision.explanation_lines == first.decision.explanation_lines
            assert dict(again.decision.context_snapshot) == dict(first.decision.context_snapshot)
        finally:
            db.close()
