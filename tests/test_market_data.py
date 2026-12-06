"""MT5 market-data transport tests.

Covers the pure transformations in :mod:`app.mt5.market_data` - rate
normalisation, record conversion and request chunking - plus the graceful
degradation path used when the ``MetaTrader5`` package is not importable.

The MT5 constants are supplied by a stub module so the mapping can be tested
without a terminal. No market values are stubbed anywhere: every value in these
tests is a clearly-labelled test fixture fed directly into the function under
test, never into the database and never presented as broker output.
"""

from __future__ import annotations

import sys
import types
from datetime import datetime, timedelta

import numpy as np
import pytest

from app.errors import MT5DataError, MT5Error, MT5UnavailableError
from app.mt5 import market_data
from app.mt5.market_data import (
    RATE_COLUMNS,
    MarketDataService,
    TickSnapshot,
    empty_frame,
    frame_to_records,
    mt5_timeframe,
    normalize_rates,
)
from app.timeutils import UTC, utc_now
from tests.conftest import MONDAY_MIDNIGHT, make_config, make_frame, ts

#: Mirrors the numpy dtype MetaTrader5 returns from copy_rates_*.
RATE_DTYPE = np.dtype(
    [
        ("time", "<i8"),
        ("open", "<f8"),
        ("high", "<f8"),
        ("low", "<f8"),
        ("close", "<f8"),
        ("tick_volume", "<u8"),
        ("spread", "<i4"),
        ("real_volume", "<u8"),
    ]
)


def raw_rates(rows: list[tuple[int, float, float, float, float, int, int, int]]) -> np.ndarray:
    """Build an MT5-shaped structured array from explicit tuples."""
    array = np.zeros(len(rows), dtype=RATE_DTYPE)
    for index, row in enumerate(rows):
        array[index] = row
    return array


def epoch(moment: datetime) -> int:
    return int(moment.timestamp())


@pytest.fixture
def fake_mt5(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """A stub ``MetaTrader5`` module exposing only the TIMEFRAME_* constants."""
    module = types.ModuleType("MetaTrader5")
    for name, value in {
        "M1": 1,
        "M5": 5,
        "M15": 15,
        "M30": 30,
        "H1": 16_385,
        "H4": 16_388,
        "D1": 16_408,
    }.items():
        setattr(module, f"TIMEFRAME_{name}", value)
    module.last_error = lambda: (0, "Success")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "MetaTrader5", module)
    monkeypatch.setattr(market_data, "MT5_AVAILABLE", True)
    return module


# ---------------------------------------------------------------------------
# Timeframe mapping
# ---------------------------------------------------------------------------
class TestTimeframeMapping:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [("M1", 1), ("M5", 5), ("M15", 15), ("M30", 30), ("H1", 16_385), ("H4", 16_388), ("D1", 16_408)],
    )
    def test_names_map_to_mt5_constants(
        self, name: str, expected: int, fake_mt5: types.ModuleType
    ) -> None:
        assert mt5_timeframe(name) == expected

    def test_normalisation_is_applied(self, fake_mt5: types.ModuleType) -> None:
        assert mt5_timeframe(" m15 ") == 15

    def test_unsupported_name_is_rejected(self, fake_mt5: types.ModuleType) -> None:
        with pytest.raises(MT5Error):
            mt5_timeframe("M7")

    def test_missing_package_raises_a_clear_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(market_data, "MT5_AVAILABLE", False)
        with pytest.raises(MT5UnavailableError):
            mt5_timeframe("M15")


# ---------------------------------------------------------------------------
# Rate normalisation
# ---------------------------------------------------------------------------
class TestNormalizeRates:
    def test_columns_and_dtypes(self) -> None:
        frame = normalize_rates(
            raw_rates([(epoch(MONDAY_MIDNIGHT), 1.1, 1.11, 1.09, 1.105, 120, 12, 0)])
        )

        assert list(frame.columns) == list(RATE_COLUMNS)
        assert frame["open"].dtype == np.float64
        assert frame["tick_volume"].dtype == np.int64
        assert frame["spread"].dtype == np.int64

    def test_epoch_seconds_become_aware_utc_timestamps(self) -> None:
        frame = normalize_rates(
            raw_rates([(epoch(MONDAY_MIDNIGHT), 1.1, 1.11, 1.09, 1.105, 120, 12, 0)])
        )

        timestamp = frame["timestamp"].iloc[0]
        assert timestamp.tzinfo is not None
        assert timestamp.to_pydatetime() == MONDAY_MIDNIGHT
        assert timestamp.to_pydatetime().tzinfo is UTC

    def test_values_are_preserved_exactly(self) -> None:
        frame = normalize_rates(
            raw_rates([(epoch(MONDAY_MIDNIGHT), 1.10012, 1.10777, 1.09865, 1.10333, 4211, 17, 999)])
        )

        row = frame.iloc[0]
        assert row["open"] == 1.10012
        assert row["high"] == 1.10777
        assert row["low"] == 1.09865
        assert row["close"] == 1.10333
        assert row["tick_volume"] == 4211
        assert row["spread"] == 17
        assert row["real_volume"] == 999

    def test_rows_are_sorted_chronologically(self) -> None:
        frame = normalize_rates(
            raw_rates(
                [
                    (epoch(MONDAY_MIDNIGHT + timedelta(minutes=30)), 1.1, 1.11, 1.09, 1.10, 1, 1, 0),
                    (epoch(MONDAY_MIDNIGHT), 1.1, 1.11, 1.09, 1.10, 1, 1, 0),
                    (epoch(MONDAY_MIDNIGHT + timedelta(minutes=15)), 1.1, 1.11, 1.09, 1.10, 1, 1, 0),
                ]
            )
        )

        assert list(frame["timestamp"]) == sorted(frame["timestamp"])

    def test_overlapping_chunk_boundaries_do_not_duplicate_bars(self) -> None:
        # Chunked downloads can re-return the bar on a boundary; it must be kept once.
        duplicates = [
            (epoch(MONDAY_MIDNIGHT), 1.1, 1.11, 1.09, 1.10, 1, 1, 0),
            (epoch(MONDAY_MIDNIGHT), 1.1, 1.11, 1.09, 1.10, 1, 1, 0),
        ]
        frame = normalize_rates(raw_rates(duplicates))
        assert len(frame) == 1

    def test_none_and_empty_inputs_produce_an_empty_frame(self) -> None:
        for value in (None, raw_rates([])):
            frame = normalize_rates(value)
            assert frame.empty
            assert list(frame.columns) == list(RATE_COLUMNS)

    def test_empty_frame_layout(self) -> None:
        frame = empty_frame()
        assert frame.empty
        assert list(frame.columns) == list(RATE_COLUMNS)
        assert str(frame["timestamp"].dtype) == "datetime64[ns, UTC]"


# ---------------------------------------------------------------------------
# Record conversion
# ---------------------------------------------------------------------------
class TestFrameToRecords:
    def test_converts_to_plain_python_types(self) -> None:
        frame = make_frame(
            [
                {
                    "timestamp": MONDAY_MIDNIGHT,
                    "open": 1.1,
                    "high": 1.11,
                    "low": 1.09,
                    "close": 1.105,
                    "tick_volume": 120,
                    "spread": 12,
                    "real_volume": 0,
                }
            ]
        )

        records = frame_to_records(frame)

        assert len(records) == 1
        record = records[0]
        assert isinstance(record["timestamp"], datetime)
        assert record["timestamp"].tzinfo is UTC
        assert isinstance(record["open"], float)
        assert isinstance(record["tick_volume"], int)
        assert record["close"] == pytest.approx(1.105)

    def test_empty_frame_yields_no_records(self) -> None:
        assert frame_to_records(empty_frame()) == []

    def test_ordering_is_preserved(self) -> None:
        frame = make_frame(
            [
                {
                    "timestamp": MONDAY_MIDNIGHT + timedelta(minutes=15 * index),
                    "open": 1.1,
                    "high": 1.11,
                    "low": 1.09,
                    "close": 1.10,
                    "tick_volume": index,
                    "spread": 1,
                    "real_volume": 0,
                }
                for index in range(4)
            ]
        )

        timestamps = [record["timestamp"] for record in frame_to_records(frame)]
        assert timestamps == sorted(timestamps)


# ---------------------------------------------------------------------------
# Request chunking
# ---------------------------------------------------------------------------
class TestRequestChunking:
    def test_windows_tile_the_range_without_gaps(self) -> None:
        service = MarketDataService(connection=None, config=None)
        service.max_bars_per_request = 4  # 4 x 15min = 1 hour per chunk

        start = ts(2026, 10, 5, 0, 0)
        end = start + timedelta(hours=3)
        windows = list(service.iter_windows(start, end, "M15"))

        assert windows[0][0] == start
        assert windows[-1][1] == end
        assert all(
            windows[index][1] == windows[index + 1][0] for index in range(len(windows) - 1)
        )
        assert all(end_ - start_ <= timedelta(hours=1) for start_, end_ in windows)

    def test_empty_range_yields_no_windows(self) -> None:
        service = MarketDataService(connection=None, config=None)
        assert list(service.iter_windows(MONDAY_MIDNIGHT, MONDAY_MIDNIGHT, "M15")) == []


# ---------------------------------------------------------------------------
# Dependency-injection surface
# ---------------------------------------------------------------------------
class TestServiceConstruction:
    def test_defaults_when_no_config_is_supplied(self) -> None:
        service = MarketDataService(connection=None)
        assert service.max_bars_per_request == 50_000

    def test_config_is_used_when_supplied(self, tmp_path) -> None:
        from tests.conftest import make_config

        config = make_config(tmp_path, MT5_MAX_BARS_PER_REQUEST="1234")
        assert MarketDataService(connection=None, config=config).max_bars_per_request == 1234


# ---------------------------------------------------------------------------
# Terminal clock offset (MT5 gives server time, not UTC)
# ---------------------------------------------------------------------------
class TestServerClockOffset:
    """MT5 epoch fields carry the broker's server clock; QuantDeck stores UTC."""

    @staticmethod
    def _service(tmp_path, **overrides) -> MarketDataService:
        return MarketDataService(connection=None, config=make_config(tmp_path, **overrides))

    @staticmethod
    def _live_bar(offset: timedelta, *, stale_by: timedelta = timedelta(0)) -> list[dict]:
        minute = utc_now().replace(second=0, microsecond=0) - stale_by
        return [{"time": int((minute + offset).timestamp())}]

    # -- conversion -------------------------------------------------------
    def test_candles_are_shifted_by_the_offset(self) -> None:
        raw = raw_rates([(epoch(MONDAY_MIDNIGHT), 1.1, 1.11, 1.09, 1.105, 1, 1, 0)])

        frame = normalize_rates(raw, server_offset=timedelta(hours=3))

        assert frame["timestamp"].iloc[0].to_pydatetime() == MONDAY_MIDNIGHT - timedelta(hours=3)

    def test_zero_offset_leaves_timestamps_untouched(self) -> None:
        raw = raw_rates([(epoch(MONDAY_MIDNIGHT), 1.1, 1.11, 1.09, 1.105, 1, 1, 0)])

        frame = normalize_rates(raw, server_offset=timedelta(0))

        assert frame["timestamp"].iloc[0].to_pydatetime() == MONDAY_MIDNIGHT

    def test_conversion_preserves_candle_values(self) -> None:
        raw = raw_rates([(epoch(MONDAY_MIDNIGHT), 1.10012, 1.10777, 1.09865, 1.10333, 42, 17, 9)])

        frame = normalize_rates(raw, server_offset=timedelta(hours=-5))

        row = frame.iloc[0]
        assert (row["open"], row["high"], row["low"], row["close"]) == (1.10012, 1.10777, 1.09865, 1.10333)
        assert row["tick_volume"] == 42 and row["spread"] == 17 and row["real_volume"] == 9

    def test_tick_timestamp_is_shifted(self) -> None:
        tick = types.SimpleNamespace(
            time=epoch(MONDAY_MIDNIGHT), bid=1.1, ask=1.2, last=0.0,
            volume=0, time_msc=1, flags=0, volume_real=0.0,
        )

        snapshot = TickSnapshot.from_namedtuple("EURUSD", tick, server_offset=timedelta(hours=3))

        assert snapshot.timestamp == MONDAY_MIDNIGHT - timedelta(hours=3)
        assert snapshot.received_at.tzinfo is UTC, "received_at is local UTC, never shifted"

    def test_tick_without_offset_is_unchanged(self) -> None:
        tick = types.SimpleNamespace(
            time=epoch(MONDAY_MIDNIGHT), bid=1.1, ask=1.2, last=0.0,
            volume=0, time_msc=1, flags=0, volume_real=0.0,
        )

        assert TickSnapshot.from_namedtuple("EURUSD", tick).timestamp == MONDAY_MIDNIGHT

    # -- configured offset -------------------------------------------------
    def test_configured_offset_is_used_verbatim(self, tmp_path) -> None:
        service = self._service(tmp_path, MT5_SERVER_UTC_OFFSET="180")

        assert service.server_utc_offset("EURUSD") == timedelta(hours=3)

    def test_negative_configured_offset(self, tmp_path) -> None:
        service = self._service(tmp_path, MT5_SERVER_UTC_OFFSET="-300")

        assert service.server_utc_offset("EURUSD") == timedelta(hours=-5)

    def test_configured_offset_needs_no_symbol(self, tmp_path) -> None:
        assert self._service(tmp_path, MT5_SERVER_UTC_OFFSET="120").server_utc_offset() == timedelta(hours=2)

    def test_set_server_offset_pins_the_value(self, tmp_path) -> None:
        service = self._service(tmp_path)

        service.set_server_offset(timedelta(hours=2))

        assert service.server_utc_offset("EURUSD") == timedelta(hours=2)

    # -- detection ---------------------------------------------------------
    def test_detection_requires_a_symbol(self, tmp_path) -> None:
        with pytest.raises(MT5DataError) as excinfo:
            self._service(tmp_path).server_utc_offset()

        assert "MT5_SERVER_UTC_OFFSET" in str(excinfo.value)

    def test_live_bar_yields_an_exact_offset(self, tmp_path, fake_mt5) -> None:
        fake_mt5.copy_rates_from_pos = lambda *a, **k: self._live_bar(timedelta(hours=3))

        assert self._service(tmp_path).detect_server_utc_offset("EURUSD") == timedelta(hours=3)

    def test_half_hour_offset_is_detected(self, tmp_path, fake_mt5) -> None:
        fake_mt5.copy_rates_from_pos = lambda *a, **k: self._live_bar(timedelta(hours=5, minutes=30))

        assert self._service(tmp_path).detect_server_utc_offset("EURUSD") == timedelta(hours=5, minutes=30)

    def test_negative_offset_is_detected(self, tmp_path, fake_mt5) -> None:
        fake_mt5.copy_rates_from_pos = lambda *a, **k: self._live_bar(timedelta(hours=-5))

        assert self._service(tmp_path).detect_server_utc_offset("EURUSD") == timedelta(hours=-5)

    def test_unaligned_staleness_is_refused(self, tmp_path, fake_mt5) -> None:
        # A closed market leaves the newest bar at an arbitrary age, which is not
        # a whole 30-minute multiple - that is the signal we can act on.
        stale = timedelta(hours=9, minutes=7)
        fake_mt5.copy_rates_from_pos = lambda *a, **k: self._live_bar(timedelta(hours=3), stale_by=stale)

        with pytest.raises(MT5DataError) as excinfo:
            self._service(tmp_path).detect_server_utc_offset("EURUSD")

        assert "closed" in str(excinfo.value)
        assert "MT5_SERVER_UTC_OFFSET" in str(excinfo.value)

    def test_implausibly_large_offset_is_refused(self, tmp_path, fake_mt5) -> None:
        fake_mt5.copy_rates_from_pos = lambda *a, **k: self._live_bar(timedelta(hours=20))

        with pytest.raises(MT5DataError):
            self._service(tmp_path).detect_server_utc_offset("EURUSD")

    def test_missing_bars_are_refused(self, tmp_path, fake_mt5) -> None:
        fake_mt5.copy_rates_from_pos = lambda *a, **k: []

        with pytest.raises(MT5DataError):
            self._service(tmp_path).detect_server_utc_offset("EURUSD")

    @pytest.mark.parametrize("bad", [None, ()])
    def test_none_from_mt5_is_refused(self, tmp_path, fake_mt5, bad) -> None:
        fake_mt5.copy_rates_from_pos = lambda *a, **k: bad

        with pytest.raises(MT5DataError):
            self._service(tmp_path).detect_server_utc_offset("EURUSD")

    def test_detection_is_cached_for_the_session(self, tmp_path, fake_mt5) -> None:
        calls: list[int] = []

        def counting_copy(*args, **kwargs):
            calls.append(1)
            return self._live_bar(timedelta(hours=3))

        fake_mt5.copy_rates_from_pos = counting_copy
        service = self._service(tmp_path)

        service.server_utc_offset("EURUSD")
        service.server_utc_offset("GBPUSD")

        assert len(calls) == 1, "the offset must be measured once per session"

    def test_reset_forces_a_re_measurement(self, tmp_path, fake_mt5) -> None:
        calls: list[int] = []

        def counting_copy(*args, **kwargs):
            calls.append(1)
            return self._live_bar(timedelta(hours=3))

        fake_mt5.copy_rates_from_pos = counting_copy
        service = self._service(tmp_path)
        service.server_utc_offset("EURUSD")

        service.reset_server_offset()
        service.server_utc_offset("EURUSD")

        assert len(calls) == 2

    def test_documented_limitation_exact_hour_staleness_is_ambiguous(self, tmp_path, fake_mt5) -> None:
        """KNOWN LIMITATION, asserted so nobody 'fixes' it by accident.

        Bar times alone cannot distinguish "the broker clock is +3h" from "the
        market closed exactly 3h ago" - both produce the same reading. QuantDeck
        therefore relies on MT5_SERVER_UTC_OFFSET (or a stored measurement) for
        that window, and the README says so.
        """
        fake_mt5.copy_rates_from_pos = lambda *a, **k: self._live_bar(
            timedelta(hours=3), stale_by=timedelta(hours=3)
        )

        # Reads as "no offset" rather than raising: the ambiguity is inherent.
        assert self._service(tmp_path).detect_server_utc_offset("EURUSD") == timedelta(0)


# ---------------------------------------------------------------------------
# Request window convention
# ---------------------------------------------------------------------------
class _StubConnection:
    """Minimal stand-in so fetch_candles can run without a terminal."""

    def require_connected(self) -> None:
        return None

    def last_error(self) -> tuple[int, str]:
        return (0, "Success")

    def error_text(self) -> str:
        return "0: Success"


class TestRequestWindowConvention:
    """Verified against a live terminal: MT5 reads date arguments as a SERVER
    wall clock when they are timezone-aware, but runs naive ones through the OS
    timezone. Both rules have to hold or every timestamp lands hours off."""

    @staticmethod
    def _service(tmp_path, **overrides) -> MarketDataService:
        values = {"MT5_SERVER_UTC_OFFSET": "180"}
        values.update(overrides)
        config = make_config(tmp_path, **values)
        return MarketDataService(connection=_StubConnection(), config=config)  # type: ignore[arg-type]

    def _capture(self, fake_mt5, bar_time=MONDAY_MIDNIGHT) -> dict:
        recorded: dict = {}

        def fake_range(symbol, timeframe, date_from, date_to):
            recorded["symbol"] = symbol
            recorded["from"] = date_from
            recorded["to"] = date_to
            return raw_rates([(epoch(bar_time), 1.1, 1.11, 1.09, 1.105, 1, 1, 0)])

        fake_mt5.copy_rates_range = fake_range
        return recorded

    def test_arguments_stay_timezone_aware(self, tmp_path, fake_mt5) -> None:
        recorded = self._capture(fake_mt5)
        service = self._service(tmp_path)
        end = utc_now() - timedelta(hours=1)

        service.fetch_candles("EURUSD", "M15", end - timedelta(days=1), end)

        assert recorded["to"].tzinfo is not None, (
            "a naive datetime would be converted through the OS timezone, "
            "shifting the window by the machine's UTC offset"
        )
        assert recorded["from"].tzinfo is not None

    def test_window_is_shifted_into_server_time(self, tmp_path, fake_mt5) -> None:
        recorded = self._capture(fake_mt5)
        service = self._service(tmp_path)
        end = utc_now() - timedelta(hours=1)
        start = end - timedelta(days=1)

        service.fetch_candles("EURUSD", "M15", start, end)

        # The broker clock leads UTC by 3 h, so the server-time window is +3 h.
        assert recorded["to"] == end + timedelta(hours=3)
        assert recorded["from"] == start + timedelta(hours=3)

    def test_response_is_converted_back_to_utc(self, tmp_path, fake_mt5) -> None:
        self._capture(fake_mt5, bar_time=MONDAY_MIDNIGHT)
        service = self._service(tmp_path)

        frame = service.fetch_candles(
            "EURUSD", "M15", MONDAY_MIDNIGHT - timedelta(days=1), MONDAY_MIDNIGHT
        )

        # Server-labelled bar time minus the measured lead = true UTC.
        assert frame["timestamp"].iloc[0].to_pydatetime() == MONDAY_MIDNIGHT - timedelta(hours=3)

    def test_full_round_trip_is_timezone_neutral(self, tmp_path, fake_mt5) -> None:
        """A bar the broker stamps at ``utc + offset`` must land on ``utc``."""
        for offset_hours in (3, 2, -5, 0):
            service = self._service(
                tmp_path, MT5_SERVER_UTC_OFFSET=str(offset_hours * 60)
            )
            moment = ts(2026, 10, 5, 9, 0)
            recorded = self._capture(fake_mt5, bar_time=moment + timedelta(hours=offset_hours))

            frame = service.fetch_candles(
                "EURUSD", "M15", moment - timedelta(days=1), moment
            )

            assert frame["timestamp"].iloc[0].to_pydatetime() == moment

    def test_empty_window_does_not_call_mt5(self, tmp_path, fake_mt5) -> None:
        calls: list[int] = []

        def fake_range(*args):
            calls.append(1)
            return raw_rates([])

        fake_mt5.copy_rates_range = fake_range
        service = self._service(tmp_path)
        moment = utc_now()

        frame = service.fetch_candles("EURUSD", "M15", moment, moment)

        assert frame.empty and calls == []
