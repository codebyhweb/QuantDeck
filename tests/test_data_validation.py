"""Candle validation and gap detection tests (requirement 26, "Market-data
validation tests").

These cover requirement 18 (validation rules) and requirement 19 (missing-candle
detection, including the distinction between a normal FX weekend closure and an
actual hole in the data).
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from app.services.validation import (
    RECURRING_BREAK_MIN_DAYS,
    classify_recurring_breaks,
    find_gaps,
    is_weekend_closure,
    summarize_gaps,
    unexpected_missing_bars,
    validate_candle,
    validate_candles,
)
from app.timeframes import TIMEFRAMES, is_valid_timeframe, timeframe_seconds
from app.timeutils import UTC, ensure_utc, from_db, to_db, utc_now
from tests.conftest import FRIDAY_EVENING, MONDAY_MIDNIGHT, candle, candle_series, ts

# The synthetic calendars used below depend on these being Fri/Mon.
assert FRIDAY_EVENING.weekday() == 4
assert MONDAY_MIDNIGHT.weekday() == 0


# ---------------------------------------------------------------------------
# Timeframe constants
# ---------------------------------------------------------------------------
class TestTimeframes:
    @pytest.mark.parametrize(
        ("name", "seconds"),
        [("M1", 60), ("M5", 300), ("M15", 900), ("M30", 1800), ("H1", 3600), ("H4", 14400), ("D1", 86400)],
    )
    def test_supported_timeframes(self, name: str, seconds: int) -> None:
        assert is_valid_timeframe(name)
        assert timeframe_seconds(name) == seconds

    def test_normalisation_and_rejection(self) -> None:
        assert is_valid_timeframe(" m15 ")
        assert not is_valid_timeframe("M7")
        assert set(TIMEFRAMES) == {"M1", "M5", "M15", "M30", "H1", "H4", "D1"}


# ---------------------------------------------------------------------------
# UTC helpers
# ---------------------------------------------------------------------------
class TestTimeutc:
    def test_db_round_trip(self) -> None:
        moment = ts(2026, 10, 5, 13, 45, 30)
        assert to_db(moment) == "2026-10-05 13:45:30"
        assert from_db("2026-10-05 13:45:30") == moment
        assert from_db(None) is None
        assert to_db(None) is None

    def test_naive_datetimes_are_treated_as_utc(self) -> None:
        naive = datetime(2026, 10, 5, 13, 45)
        assert ensure_utc(naive) == ts(2026, 10, 5, 13, 45)
        assert ensure_utc(naive).tzinfo is UTC

    def test_aware_datetimes_are_converted(self) -> None:
        from datetime import timezone

        plus_two = datetime(2026, 10, 5, 15, 45, tzinfo=timezone(timedelta(hours=2)))
        assert ensure_utc(plus_two) == ts(2026, 10, 5, 13, 45)

    def test_non_datetime_is_rejected(self) -> None:
        with pytest.raises(TypeError):
            ensure_utc("2026-10-05")  # type: ignore[arg-type]

    def test_utc_now_is_aware(self) -> None:
        assert utc_now().tzinfo is UTC


# ---------------------------------------------------------------------------
# Single-candle validation
# ---------------------------------------------------------------------------
class TestValidateCandle:
    def test_valid_candle_passes(self) -> None:
        clean, rejection = validate_candle(candle(MONDAY_MIDNIGHT))
        assert rejection is None
        assert clean is not None
        assert clean["timestamp"] == MONDAY_MIDNIGHT
        assert clean["open"] == pytest.approx(1.10000)

    def test_clean_record_is_a_copy_not_the_input(self) -> None:
        original = candle(MONDAY_MIDNIGHT)
        clean, _ = validate_candle(original)
        assert clean is not None and clean is not original

    @pytest.mark.parametrize("field", ["open", "high", "low", "close"])
    def test_negative_or_zero_price_is_rejected(self, field: str) -> None:
        record = candle(MONDAY_MIDNIGHT)
        record[field] = 0.0
        _, rejection = validate_candle(record)
        assert rejection is not None
        assert rejection.reason == "non_positive_price"

        record[field] = -1.5
        _, rejection = validate_candle(record)
        assert rejection is not None
        assert rejection.reason == "non_positive_price"

    def test_high_below_low_is_rejected(self) -> None:
        record = candle(MONDAY_MIDNIGHT, open_=1.10, high=1.05, low=1.09, close=1.06)
        _, rejection = validate_candle(record)
        assert rejection is not None
        assert rejection.reason == "high_below_low"

    def test_high_below_other_prices_is_rejected(self) -> None:
        record = candle(MONDAY_MIDNIGHT, open_=1.10, high=1.095, low=1.00, close=1.05)
        _, rejection = validate_candle(record)
        assert rejection is not None
        assert rejection.reason == "high_not_highest"

    def test_low_above_other_prices_is_rejected(self) -> None:
        record = candle(MONDAY_MIDNIGHT, open_=1.10, high=1.20, low=1.105, close=1.15)
        _, rejection = validate_candle(record)
        assert rejection is not None
        assert rejection.reason == "low_not_lowest"

    def test_missing_timestamp_is_rejected(self) -> None:
        record = candle(MONDAY_MIDNIGHT)
        del record["timestamp"]
        _, rejection = validate_candle(record)
        assert rejection is not None
        assert rejection.reason == "missing_timestamp"

    def test_naive_timestamp_is_rejected(self) -> None:
        record = candle(MONDAY_MIDNIGHT)
        record["timestamp"] = datetime(2026, 10, 5, 0, 0)  # no tzinfo
        _, rejection = validate_candle(record)
        assert rejection is not None
        assert rejection.reason == "naive_timestamp"

    def test_non_datetime_timestamp_is_rejected(self) -> None:
        record = candle(MONDAY_MIDNIGHT)
        record["timestamp"] = "2026-10-05 00:00:00"
        _, rejection = validate_candle(record)
        assert rejection is not None
        assert rejection.reason == "invalid_timestamp"

    def test_missing_price_is_rejected(self) -> None:
        record = candle(MONDAY_MIDNIGHT)
        record["close"] = None
        _, rejection = validate_candle(record)
        assert rejection is not None
        assert rejection.reason == "missing_price"

    @pytest.mark.parametrize("bad", ["abc", None])
    def test_non_numeric_price_is_rejected(self, bad: object) -> None:
        record = candle(MONDAY_MIDNIGHT)
        record["high"] = bad
        _, rejection = validate_candle(record)
        assert rejection is not None
        assert rejection.reason in ("non_numeric_price", "missing_price")

    def test_non_finite_price_is_rejected(self) -> None:
        record = candle(MONDAY_MIDNIGHT)
        record["close"] = float("inf")
        _, rejection = validate_candle(record)
        assert rejection is not None
        assert rejection.reason == "non_finite_price"

    def test_a_flat_candle_is_valid(self) -> None:
        # open == high == low == close happens on illiquid bars and is legal.
        record = candle(MONDAY_MIDNIGHT, open_=1.1, high=1.1, low=1.1, close=1.1)
        clean, rejection = validate_candle(record)
        assert rejection is None and clean is not None

    def test_optional_fields_default_to_zero(self) -> None:
        clean, _ = validate_candle({"timestamp": MONDAY_MIDNIGHT, "open": 1, "high": 1, "low": 1, "close": 1})
        assert clean is not None
        assert clean["tick_volume"] == 0 and clean["spread"] == 0 and clean["real_volume"] == 0


# ---------------------------------------------------------------------------
# Batch validation
# ---------------------------------------------------------------------------
class TestValidateCandles:
    def test_batch_splits_valid_and_rejected(self) -> None:
        records = candle_series(MONDAY_MIDNIGHT, 5)
        records.append(candle(MONDAY_MIDNIGHT, open_=-1.0))
        records.append(candle(MONDAY_MIDNIGHT, open_=1.10, high=1.05, low=1.09, close=1.06))

        result = validate_candles(records)

        assert len(result.valid) == 5
        assert result.rejected == 2
        assert result.total == 7
        assert result.reason_counts() == {
            "non_positive_price": 1,
            "high_below_low": 1,
        }

    def test_invalid_records_are_not_silently_repaired(self) -> None:
        record = candle(MONDAY_MIDNIGHT, open_=1.10, high=1.05, low=1.09, close=1.06)
        result = validate_candles([record])

        assert result.valid == []
        assert result.rejected == 1
        # The original record is untouched - QuantDeck never edits broker data.
        assert record["high"] == 1.05 and record["low"] == 1.09

    def test_empty_batch(self) -> None:
        result = validate_candles([])
        assert result.total == 0 and result.valid == [] and result.rejected == 0


# ---------------------------------------------------------------------------
# Weekend closure classification
# ---------------------------------------------------------------------------
class TestWeekendClosure:
    @pytest.mark.parametrize(
        "moment",
        [
            ts(2026, 10, 2, 21, 0),   # Friday 21:00 - close hour
            ts(2026, 10, 2, 23, 45),  # Friday night
            ts(2026, 10, 3, 3, 0),    # Saturday
            ts(2026, 10, 3, 23, 59),  # Saturday night
            ts(2026, 10, 4, 0, 0),    # Sunday 00:00
            ts(2026, 10, 4, 21, 59),  # Sunday just before the open
        ],
    )
    def test_weekend_window_is_an_expected_closure(self, moment: datetime) -> None:
        assert is_weekend_closure(moment) is True

    @pytest.mark.parametrize(
        "moment",
        [
            ts(2026, 10, 2, 19, 0),   # Friday, still trading (last bar is ~20:45)
            ts(2026, 10, 4, 22, 0),   # Sunday open
            ts(2026, 10, 5, 9, 30),   # Monday mid-session
            ts(2026, 10, 7, 14, 0),   # Wednesday
        ],
    )
    def test_trading_hours_are_not_a_closure(self, moment: datetime) -> None:
        assert is_weekend_closure(moment) is False


# ---------------------------------------------------------------------------
# Recurring session breaks
# ---------------------------------------------------------------------------
class TestRecurringBreaks:
    """A daily instrument break must not be reported as lost data.

    Found on real data: XAUUSD takes a daily break at 20:00-21:45 UTC, so the
    stored series contains one gap per day forever. Every one of them was being
    reported as "UNEXPECTED MISSING DATA" - about 250 rows per year - which is
    how a genuine two-bar hole went unnoticed in the middle of them.
    """

    #: Bars per trading day for the fixture: 00:00-19:45 then 21:45-23:45, which
    #: leaves exactly one 7-bar break (20:00-21:30) and no other gap.
    @staticmethod
    def _daily_break(days: int) -> list[datetime]:
        stamps: list[datetime] = []
        for day in range(days):
            base = ts(2026, 3, 2, 0, 0) + timedelta(days=day)
            stamps.extend(base + timedelta(minutes=15 * index) for index in range(80))
            stamps.extend(base + timedelta(minutes=15 * (index + 87)) for index in range(9))
        return stamps

    def test_a_daily_break_is_not_reported_as_unexpected(self) -> None:
        gaps = find_gaps(self._daily_break(10), "M15")

        assert gaps, "the fixture must contain gaps"
        assert all(gap.missing == 7 for gap in gaps)
        assert summarize_gaps(gaps)[1] == 0, "a scheduled break is not missing data"
        assert unexpected_missing_bars(gaps) == 0

    def test_a_daily_break_is_still_reported(self) -> None:
        gaps = find_gaps(self._daily_break(10), "M15")
        recurring = [gap for gap in gaps if gap.recurring_break]

        # Re-prioritised, not discarded: the operator can still see every one.
        assert recurring
        assert "recurring break" in recurring[0].describe()
        assert "seen on" in recurring[0].describe()
        assert all(gap.occurrences >= RECURRING_BREAK_MIN_DAYS for gap in recurring)

    def test_a_one_off_hole_is_still_unexpected(self) -> None:
        stamps = self._daily_break(10)
        # Remove two consecutive bars in the middle of a trading day: a shape that
        # does not match the daily break and does not recur.
        hole = {ts(2026, 3, 4, 10, 0), ts(2026, 3, 4, 10, 15)}
        stamps = [stamp for stamp in stamps if stamp not in hole]

        gaps = find_gaps(stamps, "M15")
        unexpected = [gap for gap in gaps if gap.unexpected]

        assert len(unexpected) == 1
        assert unexpected[0].missing == 2
        assert "UNEXPECTED" in unexpected[0].describe()
        assert unexpected_missing_bars(gaps) == 2

    def test_a_one_off_hole_does_not_hide_the_recurring_breaks(self) -> None:
        stamps = self._daily_break(10)
        hole = {ts(2026, 3, 4, 10, 0), ts(2026, 3, 4, 10, 15)}
        stamps = [stamp for stamp in stamps if stamp not in hole]

        gaps = find_gaps(stamps, "M15")

        assert any(gap.recurring_break for gap in gaps)
        assert any(gap.unexpected for gap in gaps)

    def test_too_few_occurrences_is_not_a_recurring_break(self) -> None:
        # Four days is below the threshold, so nothing is excused.
        gaps = find_gaps(self._daily_break(4), "M15")
        assert all(gap.unexpected for gap in gaps)

    def test_a_weekly_pattern_is_not_excused_by_this_mechanism(self) -> None:
        # One odd gap per week is only four occurrences in four weeks, so it stays
        # unexpected. This is what keeps a weekly outage from being auto-excused;
        # the weekend closure window is the mechanism that handles weekends.
        stamps = self._daily_break(28)
        weekly = {ts(2026, 3, 3, 10, 0), ts(2026, 3, 10, 10, 0), ts(2026, 3, 17, 10, 0), ts(2026, 3, 24, 10, 0)}
        stamps = [stamp for stamp in stamps if stamp not in weekly]

        gaps = find_gaps(stamps, "M15")
        unexpected = [gap for gap in gaps if gap.unexpected]

        assert len(unexpected) == 4
        assert all(gap.missing == 1 for gap in unexpected)

    def test_a_longer_hole_on_one_day_keeps_its_own_classification(self) -> None:
        stamps = self._daily_break(10)
        # 28 bars missing instead of the usual 7: same start time, different shape,
        # so it must not be absorbed into the recurring group.
        extra = {ts(2026, 3, 4, 20, 0) + timedelta(minutes=15 * index) for index in range(28)}
        stamps = [stamp for stamp in stamps if stamp not in extra]

        gaps = find_gaps(stamps, "M15")
        odd = [gap for gap in gaps if gap.missing > 7]

        assert len(odd) == 1
        assert odd[0].unexpected, "a one-day anomaly must not be excused as a pattern"
        assert odd[0].missing >= 28


# ---------------------------------------------------------------------------
# Gap detection
# ---------------------------------------------------------------------------
class TestFindGaps:
    def test_contiguous_series_has_no_gaps(self) -> None:
        records = candle_series(MONDAY_MIDNIGHT, 20)
        assert find_gaps([row["timestamp"] for row in records], "M15") == []

    def test_no_gaps_for_fewer_than_two_candles(self) -> None:
        assert find_gaps([], "M15") == []
        assert find_gaps([MONDAY_MIDNIGHT], "M15") == []

    def test_intraday_hole_is_unexpected(self) -> None:
        # Monday 00:00, 00:15, then 01:00 -> 00:30 and 00:45 are missing.
        records = candle_series(MONDAY_MIDNIGHT, 5, skip=(2, 3))
        gaps = find_gaps([row["timestamp"] for row in records], "M15")

        assert len(gaps) == 1
        gap = gaps[0]
        assert gap.unexpected is True
        assert gap.expected_closure is False
        assert gap.missing == 2
        assert gap.first_missing == MONDAY_MIDNIGHT + timedelta(minutes=30)
        assert gap.last_missing == MONDAY_MIDNIGHT + timedelta(minutes=45)
        assert "UNEXPECTED MISSING DATA" in gap.describe()

    def test_weekend_hole_is_an_expected_closure(self) -> None:
        # Friday 20:45 then Sunday 22:00: the whole FX weekend is missing.
        timestamps = [
            ts(2026, 10, 2, 20, 45),
            ts(2026, 10, 4, 22, 0),
        ]
        gaps = find_gaps(timestamps, "M15")

        assert len(gaps) == 1
        gap = gaps[0]
        assert gap.expected_closure is True
        assert gap.unexpected is False
        # Fri 21:00-23:45 (12) + all of Saturday (96) + Sun 00:00-21:45 (88).
        assert gap.missing == 196
        assert "expected market closure" in gap.describe()

    def test_daily_candles_across_a_weekend_are_expected(self) -> None:
        timestamps = [ts(2026, 10, 2), ts(2026, 10, 5)]  # Friday -> Monday
        gaps = find_gaps(timestamps, "D1")

        assert len(gaps) == 1
        assert gaps[0].missing == 2  # Saturday + Sunday
        assert gaps[0].expected_closure is True

    def test_a_gap_spanning_the_weekend_and_weekday_is_unexpected(self) -> None:
        # Missing bars include Monday, so this cannot be a pure weekend closure.
        timestamps = [ts(2026, 10, 2, 20, 45), ts(2026, 10, 5, 2, 0)]
        gaps = find_gaps(timestamps, "M15")

        assert len(gaps) == 1
        assert gaps[0].unexpected is True

    def test_multiple_gaps_are_ordered(self) -> None:
        base = MONDAY_MIDNIGHT
        timestamps = [
            base,
            base + timedelta(minutes=15),
            base + timedelta(minutes=60),   # gap: 2 bars
            base + timedelta(minutes=75),
            base + timedelta(minutes=180),  # gap: 6 bars
        ]
        gaps = find_gaps(timestamps, "M15")

        assert [gap.missing for gap in gaps] == [2, 6]
        assert gaps[0].first_missing < gaps[1].first_missing

    def test_duplicate_timestamps_are_ignored(self) -> None:
        timestamps = [MONDAY_MIDNIGHT, MONDAY_MIDNIGHT, MONDAY_MIDNIGHT + timedelta(minutes=15)]
        assert find_gaps(timestamps, "M15") == []

    def test_summarize_gaps(self) -> None:
        timestamps = [
            ts(2026, 10, 2, 20, 45),
            ts(2026, 10, 4, 22, 0),          # expected weekend closure
            ts(2026, 10, 5, 0, 0),           # unexpected hole
        ]
        gaps = find_gaps(timestamps, "M15")
        gap_count, unexpected, missing = summarize_gaps(gaps)

        assert gap_count == 2
        assert unexpected == 1
        assert missing == gaps[0].missing + gaps[1].missing

    def test_missing_bars_total_includes_expected_closures(self) -> None:
        # The total counts every missing bar; the "real" figure excludes the
        # weekend closure. Conflating the two overstates data loss, which is
        # exactly the bug this helper exists to prevent.
        gaps = find_gaps([ts(2026, 10, 2, 20, 45), ts(2026, 10, 4, 22, 0)], "M15")

        _, _, total_missing = summarize_gaps(gaps)
        assert total_missing == 196
        assert unexpected_missing_bars(gaps) == 0

    def test_unexpected_missing_bars_counts_only_real_holes(self) -> None:
        timestamps = [
            ts(2026, 10, 2, 20, 45),
            ts(2026, 10, 4, 22, 0),          # expected weekend closure (196 bars)
            ts(2026, 10, 5, 0, 0),           # unexpected hole (7 bars)
        ]
        gaps = find_gaps(timestamps, "M15")

        assert unexpected_missing_bars(gaps) == 7
        assert summarize_gaps(gaps)[2] == 203

    def test_unexpected_missing_bars_is_zero_for_a_clean_series(self) -> None:
        assert unexpected_missing_bars([]) == 0

    def test_summarize_empty(self) -> None:
        assert summarize_gaps([]) == (0, 0, 0)
