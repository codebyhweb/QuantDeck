"""Closed-candle policy and look-ahead protection tests.

Phase-2 requirements 8, 43 and 44. These are the highest-value tests in Phase 2:
a look-ahead bug makes every downstream number meaningless while still looking
plausible, and it cannot be spotted by reading the strategy.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest

from app.analysis.candles import (
    FRAME_COLUMNS,
    candle_close_time,
    check_history,
    closed_candles,
    empty_frame,
    frame_from_candle_rows,
    frame_from_records,
    is_closed,
    latest_closed_row,
    latest_closed_timestamp,
    signal_moment,
    truncate_to_moment,
)
from app.database.repositories import CandleRow
from app.timeutils import UTC
from tests.conftest import MONDAY_MIDNIGHT, candles_from_closes, ramp, series_ending_at

#: 2026-10-05 10:00 UTC - a Monday, safely inside the trading week.
TEN_AM = datetime(2026, 10, 5, 10, 0, tzinfo=UTC)


class TestCandleCloseTime:
    def test_close_time_is_open_plus_the_period(self) -> None:
        assert candle_close_time(TEN_AM, "M15") == datetime(2026, 10, 5, 10, 15, tzinfo=UTC)
        assert candle_close_time(TEN_AM, "H1") == datetime(2026, 10, 5, 11, 0, tzinfo=UTC)
        assert candle_close_time(TEN_AM, "H4") == datetime(2026, 10, 5, 14, 0, tzinfo=UTC)

    def test_naive_input_is_treated_as_utc_not_local(self) -> None:
        naive = datetime(2026, 10, 5, 10, 0)
        assert candle_close_time(naive, "M15") == datetime(2026, 10, 5, 10, 15, tzinfo=UTC)


class TestIsClosed:
    def test_a_forming_candle_is_not_closed(self) -> None:
        # The M15 bar stamped 10:00 covers 10:00 -> 10:15. At 10:05 it is forming.
        assert is_closed(TEN_AM, "M15", datetime(2026, 10, 5, 10, 5, tzinfo=UTC)) is False

    def test_the_boundary_instant_counts_as_closed(self) -> None:
        # The bar that closes exactly now belongs to the finished side.
        assert is_closed(TEN_AM, "M15", datetime(2026, 10, 5, 10, 15, tzinfo=UTC)) is True

    def test_after_the_close_it_is_closed(self) -> None:
        assert is_closed(TEN_AM, "M15", datetime(2026, 10, 5, 10, 16, tzinfo=UTC)) is True


class TestLatestClosedTimestamp:
    def test_returns_the_most_recent_finished_bar_open_time(self) -> None:
        # At 10:30:20 the newest finished M15 bar is the one stamped 10:15.
        moment = datetime(2026, 10, 5, 10, 30, 20, tzinfo=UTC)
        assert latest_closed_timestamp("M15", moment) == datetime(2026, 10, 5, 10, 15, tzinfo=UTC)

    def test_on_the_boundary_it_returns_that_bar(self) -> None:
        moment = datetime(2026, 10, 5, 10, 30, tzinfo=UTC)
        assert latest_closed_timestamp("M15", moment) == datetime(2026, 10, 5, 10, 15, tzinfo=UTC)

    def test_aligns_h4_to_the_four_hour_grid(self) -> None:
        moment = datetime(2026, 10, 5, 11, 30, tzinfo=UTC)
        assert latest_closed_timestamp("H4", moment) == datetime(2026, 10, 5, 4, 0, tzinfo=UTC)


class TestClosedCandles:
    def test_drops_the_forming_bar(self) -> None:
        # Bars 09:30 .. 10:30, so the frame straddles the evaluation moment.
        frame = series_ending_at(
            ramp(5, start_value=1.0, step_value=0.001), last_open=TEN_AM + timedelta(minutes=30)
        )

        # At 10:20 the 10:15 bar (closing 10:30) and the 10:30 bar are still
        # forming; 09:30, 09:45 and 10:00 are done.
        closed = closed_candles(frame, "M15", datetime(2026, 10, 5, 10, 20, tzinfo=UTC))

        assert len(closed) == 3
        assert closed["timestamp"].iloc[-1] == pd.Timestamp(
            datetime(2026, 10, 5, 10, 0, tzinfo=UTC)
        )

    def test_keeps_the_bar_that_just_closed(self) -> None:
        frame = series_ending_at(
            ramp(5, start_value=1.0, step_value=0.001), last_open=TEN_AM + timedelta(minutes=30)
        )
        # At exactly 10:30 the 10:15 bar has just completed and must be included.
        closed = closed_candles(frame, "M15", datetime(2026, 10, 5, 10, 30, tzinfo=UTC))
        assert len(closed) == 4
        assert closed["timestamp"].iloc[-1] == pd.Timestamp(
            datetime(2026, 10, 5, 10, 15, tzinfo=UTC)
        )

    def test_returns_an_empty_frame_when_nothing_has_closed(self) -> None:
        frame = candles_from_closes([1.0, 1.1], start=TEN_AM)
        closed = closed_candles(frame, "M15", datetime(2026, 10, 5, 10, 0, 30, tzinfo=UTC))
        assert closed.empty

    def test_resets_the_index_so_iloc_matches_position(self) -> None:
        frame = candles_from_closes(ramp(6, start_value=1.0, step_value=0.001), start=TEN_AM)
        closed = closed_candles(frame, "M15", datetime(2026, 10, 5, 10, 45, tzinfo=UTC))
        assert list(closed.index) == list(range(len(closed)))

    def test_is_idempotent(self) -> None:
        # Filtering an already-filtered frame must not remove more bars.
        frame = candles_from_closes(ramp(6, start_value=1.0, step_value=0.001), start=TEN_AM)
        moment = datetime(2026, 10, 5, 10, 30, tzinfo=UTC)
        once = closed_candles(frame, "M15", moment)
        twice = closed_candles(once, "M15", moment)
        assert len(once) == len(twice)


class TestTruncateToMoment:
    """The multi-timeframe look-ahead guard."""

    def test_a_higher_timeframe_bar_that_is_still_forming_is_excluded(self) -> None:
        # The M15 candle stamped 10:00 closes at 10:15. The H1 candle stamped
        # 10:00 does not close until 11:00, so it must not be used - even though
        # it is present in the frame, because the database always has it.
        h1 = candles_from_closes(
            ramp(4, start_value=1.0, step_value=0.01),
            start=datetime(2026, 10, 5, 8, 0, tzinfo=UTC),
            step=timedelta(hours=1),
        )
        moment = datetime(2026, 10, 5, 10, 15, tzinfo=UTC)

        usable = truncate_to_moment(h1, "H1", moment)

        assert len(usable) == 2  # 08:00 and 09:00; 10:00 is still open at 10:15
        assert usable["timestamp"].iloc[-1] == pd.Timestamp(datetime(2026, 10, 5, 9, 0, tzinfo=UTC))

    def test_the_h4_bar_covering_the_signal_moment_is_excluded(self) -> None:
        h4 = candles_from_closes(
            ramp(3, start_value=1.0, step_value=0.01),
            start=datetime(2026, 10, 5, 0, 0, tzinfo=UTC),
            step=timedelta(hours=4),
        )
        # H4 bars: 00:00 (closes 04:00), 04:00 (closes 08:00), 08:00 (closes 12:00).
        usable = truncate_to_moment(h4, "H4", datetime(2026, 10, 5, 10, 15, tzinfo=UTC))
        assert len(usable) == 2
        assert usable["timestamp"].iloc[-1] == pd.Timestamp(datetime(2026, 10, 5, 4, 0, tzinfo=UTC))

    def test_keeps_a_bar_that_closed_exactly_at_the_moment(self) -> None:
        h1 = candles_from_closes(
            ramp(3, start_value=1.0, step_value=0.01),
            start=datetime(2026, 10, 5, 8, 0, tzinfo=UTC),
            step=timedelta(hours=1),
        )
        usable = truncate_to_moment(h1, "H1", datetime(2026, 10, 5, 10, 0, tzinfo=UTC))
        assert len(usable) == 2

    def test_signal_moment_is_the_entry_candles_close(self) -> None:
        assert signal_moment(TEN_AM, "M15") == datetime(2026, 10, 5, 10, 15, tzinfo=UTC)


class TestLatestClosedRow:
    def test_returns_the_last_finished_bar(self) -> None:
        frame = candles_from_closes(ramp(5, start_value=1.0, step_value=0.001), start=TEN_AM)
        row = latest_closed_row(frame, "M15", datetime(2026, 10, 5, 10, 20, tzinfo=UTC))
        assert row is not None
        assert row["timestamp"] == pd.Timestamp(datetime(2026, 10, 5, 10, 0, tzinfo=UTC))

    def test_returns_none_when_nothing_has_closed(self) -> None:
        frame = candles_from_closes([1.0], start=TEN_AM)
        assert latest_closed_row(frame, "M15", datetime(2026, 10, 5, 10, 1, tzinfo=UTC)) is None


class TestFrameBuilding:
    def test_sorts_and_deduplicates(self) -> None:
        records = [
            {"timestamp": datetime(2026, 10, 5, 10, 15, tzinfo=UTC), "open": 1.0, "high": 1.1, "low": 0.9, "close": 1.05},
            {"timestamp": datetime(2026, 10, 5, 10, 0, tzinfo=UTC), "open": 1.0, "high": 1.1, "low": 0.9, "close": 1.0},
            {"timestamp": datetime(2026, 10, 5, 10, 15, tzinfo=UTC), "open": 1.0, "high": 1.2, "low": 0.9, "close": 1.15},
        ]
        frame = frame_from_records(records)
        assert len(frame) == 2
        assert list(frame.columns) == list(FRAME_COLUMNS)
        # Last occurrence wins, so the more complete row survives.
        assert frame["high"].iloc[-1] == pytest.approx(1.2)

    def test_empty_input_produces_the_right_columns(self) -> None:
        frame = frame_from_records([])
        assert frame.empty
        assert list(frame.columns) == list(FRAME_COLUMNS)
        assert list(empty_frame().columns) == list(FRAME_COLUMNS)

    def test_accepts_stored_timestamp_text(self) -> None:
        frame = frame_from_records(
            [{"timestamp": "2026-10-05 10:00:00", "open": 1.0, "high": 1.1, "low": 0.9, "close": 1.0}]
        )
        assert frame["timestamp"].iloc[0] == pd.Timestamp(datetime(2026, 10, 5, 10, 0, tzinfo=UTC))

    def test_builds_from_repository_rows(self) -> None:
        rows = [
            CandleRow(
                symbol="EURUSD",
                timeframe="M15",
                timestamp=MONDAY_MIDNIGHT,
                open=1.0,
                high=1.1,
                low=0.9,
                close=1.05,
                tick_volume=10,
                spread=12,
                real_volume=0,
            )
        ]
        frame = frame_from_candle_rows(rows)
        assert len(frame) == 1
        assert frame["spread"].iloc[0] == 12


class TestCheckHistory:
    def test_reports_success_with_enough_bars(self) -> None:
        frame = candles_from_closes(ramp(400, start_value=1.0, step_value=0.0001), start=TEN_AM)
        check = check_history(frame, 300, "M15")
        assert check.ok
        assert check.available == 400

    def test_reports_the_shortfall_with_a_readable_reason(self) -> None:
        frame = candles_from_closes(ramp(50, start_value=1.0, step_value=0.0001), start=TEN_AM)
        check = check_history(frame, 300, "M15")
        assert not check.ok
        assert "50" in check.reason
        assert "sync-history" in check.reason


class TestLookAheadGuarantee:
    """The property that matters: a decision cannot see the future."""

    def test_higher_timeframe_values_are_identical_before_and_after_a_new_bar(self) -> None:
        # The frame is extended with a bar that opens AFTER the signal moment -
        # exactly what happens when the engine is re-run a few minutes later.
        # Everything usable at the signal moment must be byte-identical.
        moment = datetime(2026, 10, 5, 10, 15, tzinfo=UTC)
        first_hour = candles_from_closes(
            ramp(3, start_value=1.0, step_value=0.01),
            start=datetime(2026, 10, 5, 8, 0, tzinfo=UTC),
            step=timedelta(hours=1),
        )
        extended = frame_from_records(
            list(first_hour.to_dict("records"))
            + [
                {
                    "timestamp": datetime(2026, 10, 5, 11, 0, tzinfo=UTC),
                    "open": 5.0,
                    "high": 9.0,
                    "low": 0.1,
                    "close": 9.0,
                }
            ]
        )

        before = truncate_to_moment(first_hour, "H1", moment)
        after = truncate_to_moment(extended, "H1", moment)

        assert len(before) == len(after)
        assert list(before["close"]) == list(after["close"])
