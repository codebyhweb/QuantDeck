"""History synchronization tests.

The transport layer is replaced by a stub that returns candles for the requested
window (behaving like ``copy_rates_range``), while symbol validation, candle
validation, gap detection, storage and sync-run bookkeeping all run for real.
That is what makes these tests meaningful without a live broker - requirement 26
explicitly asks for unit tests that do not need MT5 installed.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Mapping

import pytest

from app.config import Config
from app.database.repositories import (
    STATUS_EMPTY,
    STATUS_FAILED,
    STATUS_PARTIAL,
    STATUS_SUCCESS,
    Repositories,
)
from app.errors import MT5DataError
from app.mt5.symbols import SymbolDetails, SymbolResolution, SymbolService
from app.services.history_service import WINDOW_OVERLAP_BARS, HistoryService, SyncProgress
from app.timeutils import ensure_utc, to_db, utc_now
from tests.conftest import candle_series, make_config, make_frame

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------
_SYMBOL_DETAILS = {
    "EURUSD": SymbolDetails(
        symbol="EURUSD", description="Euro vs US Dollar", digits=5, point=0.00001,
        is_visible=True, is_selected=True,
    ),
    "GBPUSD": SymbolDetails(
        symbol="GBPUSD", description="British Pound vs US Dollar", digits=5, point=0.00001,
        is_visible=True, is_selected=True,
    ),
    "XAUUSD": SymbolDetails(
        symbol="XAUUSD", description="Gold vs US Dollar", digits=2, point=0.01,
        is_visible=True, is_selected=True,
    ),
}


class StubSymbolService(SymbolService):
    """SymbolService that resolves from a fixed table instead of a terminal."""

    def __init__(self, available: Mapping[str, SymbolDetails] | None = None) -> None:
        super().__init__(connection=None)  # type: ignore[arg-type]
        self._available = dict(available if available is not None else _SYMBOL_DETAILS)

    def resolve(self, symbol: str, *, select: bool = True) -> SymbolResolution:
        requested = (symbol or "").strip().upper()
        details = self._available.get(requested)
        if details is None:
            return SymbolResolution(
                requested=requested,
                suggestions=("EURUSDm",),
                error=f"Symbol {requested!r} does not exist at this broker (mt5.symbol_info error 1: Success).",
            )
        return SymbolResolution(requested=requested, details=details)


class StubMarketData:
    """Stands in for the MT5 transport, honouring the requested window."""

    def __init__(self, series: dict[tuple[str, str], Any]) -> None:
        self.series = series
        self.calls: list[dict[str, Any]] = []
        #: Terminal clock offset reported to HistoryService (UTC in tests).
        self.offset = timedelta(0)

    def server_utc_offset(self, symbol: str | None = None) -> timedelta:
        return self.offset

    def fetch_candles(
        self, symbol: str, timeframe: str, start: datetime, end: datetime, **_: Any
    ):
        start_utc, end_utc = ensure_utc(start), ensure_utc(end)
        self.calls.append(
            {"symbol": symbol, "timeframe": timeframe, "start": start_utc, "end": end_utc}
        )
        data = self.series.get((symbol, timeframe), [])
        if isinstance(data, Exception):
            raise data
        records = [row for row in data if start_utc <= row["timestamp"] <= end_utc]
        return make_frame(records)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def floor_to_step(moment: datetime, step: timedelta) -> datetime:
    """Round *moment* down to a multiple of *step* since the epoch."""
    seconds = int(step.total_seconds())
    return moment - timedelta(seconds=int(moment.timestamp()) % seconds)


def series_ending_now(count: int, *, step: timedelta = timedelta(minutes=15)) -> list[dict]:
    """A contiguous run of candles whose newest bar is the current bar."""
    end = floor_to_step(utc_now(), step)
    start = end - (count - 1) * step
    return candle_series(start, count, step=step)


def build_service(
    config: Config,
    repos: Repositories,
    series: dict[tuple[str, str], Any],
) -> tuple[HistoryService, StubMarketData]:
    market = StubMarketData(series)
    service = HistoryService(config, StubSymbolService(), market, repos)
    return service, market


@pytest.fixture
def history_env(tmp_path, repos: Repositories):
    config = make_config(tmp_path, SYMBOLS="EURUSD,GBPUSD", SYNC_TIMEFRAMES="M15,H1", HISTORY_DAYS="30")
    series = {
        ("EURUSD", "M15"): series_ending_now(40),
        ("EURUSD", "H1"): candle_series(
            floor_to_step(utc_now(), timedelta(hours=1)) - timedelta(hours=39), 40, step=timedelta(hours=1)
        ),
        ("GBPUSD", "M15"): series_ending_now(20),
        ("GBPUSD", "H1"): [],
    }
    service, market = build_service(config, repos, series)
    return service, market, config, repos


# ---------------------------------------------------------------------------
# Download window
# ---------------------------------------------------------------------------
class TestSyncWindow:
    def test_first_sync_requests_the_configured_history_window(self, history_env) -> None:
        service, market, config, _ = history_env

        result = service.sync_one("EURUSD", "M15")

        assert result.status == STATUS_SUCCESS
        assert len(market.calls) == 1
        window = market.calls[0]["end"] - market.calls[0]["start"]
        assert abs(window - timedelta(days=config.history_days)) < timedelta(seconds=5)

    def test_incremental_sync_re_verifies_a_tail_overlap(self, history_env) -> None:
        service, market, _, repos = history_env
        service.sync_one("EURUSD", "M15")
        latest = repos.candles.latest_timestamp("EURUSD", "M15")

        service.sync_one("EURUSD", "M15")

        assert len(market.calls) == 2
        # The window starts a few bars *before* the newest stored bar, so a bar
        # the broker revised and a hole just behind the newest bar are both
        # re-requested. A strictly forward window repairs neither.
        assert market.calls[1]["start"] == latest - timedelta(minutes=15 * WINDOW_OVERLAP_BARS)
        assert market.calls[1]["start"] < latest

    def test_incremental_sync_re_requests_the_tail_overlap(self, history_env) -> None:
        service, _, _, _ = history_env
        first = service.sync_one("EURUSD", "M15")

        second = service.sync_one("EURUSD", "M15")

        # One bar is new on top of the overlap; the overlap itself was already
        # stored, so it is re-fetched and re-compared but counts as unchanged.
        # Re-requesting it is the whole point: a value the broker revised, or a
        # hole just behind the newest bar, is otherwise never looked at again.
        assert first.rows_inserted > 1
        assert second.rows_received == 1 + WINDOW_OVERLAP_BARS
        assert second.rows_inserted == 0
        assert second.rows_updated == 0

    def test_incremental_sync_repairs_a_revised_recent_bar(self, history_env) -> None:
        """The defect that motivated the overlap, as a test.

        A broker can revise the close of a bar it has already published. Before
        the overlap existed, such a bar sat wrong in the database forever while
        the sync reported success, because the incremental window started *at*
        the newest stored bar and never re-read anything older.
        """
        service, _, _, repos = history_env
        service.sync_one("EURUSD", "M15")

        latest = repos.candles.latest_timestamp("EURUSD", "M15")
        before = repos.candles.latest_candles("EURUSD", "M15", limit=1)[0]
        assert before.timestamp == latest

        # Simulate the broker having revised the newest bar. The corruption has to
        # satisfy the schema's OHLC constraints, so the close is moved to the high
        # (or the low, for a bar that closed on its high) - a definite change that
        # is still a legal bar.
        target = before.high if before.close != before.high else before.low
        assert target != before.close, "the fixture bar must have a range to corrupt"
        repos.db.execute(
            "UPDATE candles SET close = ? WHERE symbol = ? AND timeframe = ? "
            "AND timestamp = ?",
            (target, "EURUSD", "M15", to_db(latest)),
        )
        corrupted = repos.candles.latest_candles("EURUSD", "M15", limit=1)[0]
        assert corrupted.close == target

        result = service.sync_one("EURUSD", "M15")

        repaired = repos.candles.latest_candles("EURUSD", "M15", limit=1)[0]
        assert repaired.close == before.close, "the re-verified bar must be corrected"
        assert result.rows_updated == 1

    def test_full_refresh_ignores_stored_data(self, history_env) -> None:
        service, market, config, _ = history_env
        service.sync_one("EURUSD", "M15")

        service.sync_one("EURUSD", "M15", full=True)

        window = market.calls[1]["end"] - market.calls[1]["start"]
        assert abs(window - timedelta(days=config.history_days)) < timedelta(seconds=5)

    def test_full_refresh_still_respects_uniqueness(self, history_env) -> None:
        service, _, _, repos = history_env
        first = service.sync_one("EURUSD", "M15")

        second = service.sync_one("EURUSD", "M15", full=True)

        assert second.rows_inserted == 0
        assert second.rows_unchanged == first.rows_inserted
        assert repos.candles.count("EURUSD", "M15") == first.rows_inserted


# ---------------------------------------------------------------------------
# Storage behaviour
# ---------------------------------------------------------------------------
class TestSyncStorage:
    def test_candles_are_stored(self, history_env) -> None:
        service, _, _, repos = history_env

        result = service.sync_one("EURUSD", "M15")

        assert result.rows_inserted == 40
        assert repos.candles.count("EURUSD", "M15") == 40

    def test_repeated_sync_does_not_duplicate(self, history_env) -> None:
        service, _, _, repos = history_env
        service.sync_one("EURUSD", "M15")

        second = service.sync_one("EURUSD", "M15")
        third = service.sync_one("EURUSD", "M15")

        assert second.rows_inserted == 0 and third.rows_inserted == 0
        assert repos.candles.count("EURUSD", "M15") == 40

    def test_changed_last_candle_is_updated(self, history_env) -> None:
        service, market, _, repos = history_env
        service.sync_one("EURUSD", "M15")

        # Simulate the newest bar having formed further since the last sync.
        series = market.series[("EURUSD", "M15")]
        series[-1] = {**series[-1], "close": 1.99999, "high": 1.99999}

        result = service.sync_one("EURUSD", "M15")

        assert result.rows_updated == 1
        assert result.rows_inserted == 0
        stored = repos.candles.latest_candles("EURUSD", "M15", limit=1)[0]
        assert stored.close == pytest.approx(1.99999)

    def test_empty_mt5_response_is_recorded_as_empty(self, history_env) -> None:
        service, _, _, repos = history_env

        result = service.sync_one("GBPUSD", "H1")

        assert result.status == STATUS_EMPTY
        assert result.rows_received == 0
        assert repos.candles.count("GBPUSD", "H1") == 0

    def test_invalid_candles_are_rejected_and_not_stored(self, history_env) -> None:
        service, market, _, repos = history_env
        series = market.series[("EURUSD", "M15")]
        # Corrupt one candle inside the window: high below low is impossible.
        series[5] = {**series[5], "high": 1.05, "low": 1.09}

        result = service.sync_one("EURUSD", "M15")

        assert result.rows_rejected == 1
        assert result.rejection_reasons == {"high_below_low": 1}
        assert result.rows_inserted == 39
        assert repos.candles.count("EURUSD", "M15") == 39
        # The rejection is recorded on the sync run for later inspection.
        assert "high_below_low" in (repos.sync_runs.recent(1)[0]["error_message"] or "")

    def test_unexpected_gaps_are_reported(self, history_env) -> None:
        from datetime import timezone

        service, market, _, _ = history_env
        # Mid-week series so the gap cannot fall in the weekend closure window.
        midweek_start = datetime(2026, 10, 14, 0, 0, tzinfo=timezone.utc)
        series = candle_series(midweek_start, 40, step=timedelta(minutes=15))
        series = [row for index, row in enumerate(series) if index not in (10, 11, 12)]

        market.series[("EURUSD", "M15")] = series
        result = service.sync_one("EURUSD", "M15")

        assert result.unexpected_gaps == 1
        assert result.unexpected_missing_bars == 3


# ---------------------------------------------------------------------------
# Sliced storage (large downloads)
# ---------------------------------------------------------------------------
class TestSliceStorage:
    """A year of M1 is ~525k bars; storing must not depend on holding it all at once."""

    def test_frame_larger_than_the_slice_size_is_fully_stored(
        self, history_env, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from app.services import history_service

        monkeypatch.setattr(history_service, "STORE_SLICE", 7)
        service, _, _, repos = history_env

        result = service.sync_one("EURUSD", "M15")

        assert result.rows_received == 40
        assert result.rows_inserted == 40
        assert result.rows_updated == 0
        assert repos.candles.count("EURUSD", "M15") == 40

    def test_slicing_does_not_break_idempotency(
        self, history_env, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from app.services import history_service

        monkeypatch.setattr(history_service, "STORE_SLICE", 3)
        service, _, _, repos = history_env
        service.sync_one("EURUSD", "M15")

        second = service.sync_one("EURUSD", "M15")

        assert second.rows_inserted == 0
        assert repos.candles.count("EURUSD", "M15") == 40

    def test_rejections_are_summed_across_slices(
        self, history_env, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from app.services import history_service

        monkeypatch.setattr(history_service, "STORE_SLICE", 5)
        service, market, _, repos = history_env
        series = market.series[("EURUSD", "M15")]
        for index in (3, 17):
            series[index] = {**series[index], "high": 1.05, "low": 1.09}

        result = service.sync_one("EURUSD", "M15")

        assert result.rows_rejected == 2
        assert result.rejection_reasons == {"high_below_low": 2}
        assert result.rows_inserted == 38
        assert repos.candles.count("EURUSD", "M15") == 38

    def test_store_frame_totals_match_a_single_slice(
        self, history_env, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from app.services import history_service

        service, market, _, repos = history_env
        frame = make_frame(market.series[("EURUSD", "M15")])

        sliced = SyncProgress()
        service._store_frame("EURUSD", "M15", frame, sliced, slice_size=1)

        whole = SyncProgress()
        service._store_frame("EURUSD", "M15", frame, whole)

        assert sliced.rows_received == whole.rows_received == 40
        # The second pass sees identical stored values, so it is all "unchanged".
        assert sliced.counts.inserted == 40
        assert whole.counts.inserted == 0 and whole.counts.unchanged == 40
        assert repos.candles.count("EURUSD", "M15") == 40

    def test_empty_frame_is_a_no_op(self, history_env) -> None:
        service, _, _, _ = history_env
        progress = SyncProgress()

        service._store_frame("EURUSD", "H1", make_frame([]), progress)

        assert progress.rows_received == 0
        assert progress.counts.total == 0
        assert progress.rows_rejected == 0


# ---------------------------------------------------------------------------
# Audit-trail truthfulness
# ---------------------------------------------------------------------------
class TestSyncAuditTrail:
    """data_sync_runs must describe what is actually in the database."""

    def test_rows_dropped_runs_are_recorded_as_partial(self, history_env, monkeypatch) -> None:
        service, market, _, repos = history_env
        series = market.series[("EURUSD", "M15")]
        series[4] = {**series[4], "high": 1.05, "low": 1.09}

        result = service.sync_one("EURUSD", "M15")

        assert result.status == STATUS_PARTIAL
        assert result.ok is True, "a partial sync still stored real data"
        assert result.rows_rejected == 1
        row = repos.sync_runs.recent(1)[0]
        assert row["status"] == STATUS_PARTIAL
        assert row["rows_received"] == 40
        assert row["rows_inserted"] == 39
        assert "high_below_low" in (row["error_message"] or "")
        assert "PARTIAL" in result.describe()

    def test_clean_sync_is_still_recorded_as_success(self, history_env) -> None:
        service, _, _, repos = history_env

        result = service.sync_one("EURUSD", "M15")

        assert result.status == STATUS_SUCCESS
        assert repos.sync_runs.recent(1)[0]["status"] == STATUS_SUCCESS
        assert repos.sync_runs.recent(1)[0]["error_message"] is None

    def test_failure_reports_rows_already_committed(self, history_env, monkeypatch) -> None:
        """A mid-download failure must not claim zero rows were written."""
        from app.services import history_service

        service, _, _, repos = history_env
        monkeypatch.setattr(history_service, "STORE_SLICE", 5)

        original = repos.candles.upsert_many
        calls = {"n": 0}

        def flaky_upsert(symbol, timeframe, records, **kwargs):
            calls["n"] += 1
            if calls["n"] == 3:
                raise MT5DataError("connection lost mid-download")
            return original(symbol, timeframe, records, **kwargs)

        monkeypatch.setattr(repos.candles, "upsert_many", flaky_upsert)

        result = service.sync_one("EURUSD", "M15")

        # Two 5-row slices committed before the third failed.
        assert result.status == STATUS_FAILED
        assert result.rows_inserted == 10
        assert repos.candles.count("EURUSD", "M15") == 10

        row = repos.sync_runs.recent(1)[0]
        assert row["status"] == STATUS_FAILED
        assert row["rows_inserted"] == 10, "the audit row must match the database"
        assert "connection lost" in (row["error_message"] or "")
        assert row["completed_at"] is not None

    def test_failure_before_any_write_reports_zero(self, history_env, monkeypatch) -> None:
        service, market, _, repos = history_env
        market.series[("EURUSD", "M15")] = MT5DataError("no data")

        result = service.sync_one("EURUSD", "M15")

        assert result.status == STATUS_FAILED
        assert result.rows_inserted == 0
        assert repos.sync_runs.recent(1)[0]["rows_inserted"] == 0

    def test_failure_records_the_requested_window(self, history_env, monkeypatch) -> None:
        service, market, _, repos = history_env
        series = market.series[("EURUSD", "M15")]
        series[7] = {**series[7], "close": -5.0}   # invalid -> rejected, not a failure

        result = service.sync_one("EURUSD", "M15")
        row = repos.sync_runs.recent(1)[0]

        assert result.requested_from is not None and result.requested_to is not None
        assert row["requested_from"] is not None and row["requested_to"] is not None


class TestSyncProgress:
    def test_accumulates_across_slices(self) -> None:
        from app.database.connection import InsertCounts

        progress = SyncProgress()
        progress.add_slice(10, InsertCounts(inserted=8, updated=1, unchanged=1), 0, {})
        progress.add_slice(5, InsertCounts(inserted=5), 2, {"non_positive_price": 2})

        assert progress.rows_received == 15
        assert progress.counts.inserted == 13
        assert progress.counts.updated == 1
        assert progress.rows_rejected == 2
        assert progress.rejection_reasons == {"non_positive_price": 2}

    def test_merges_reason_counts(self) -> None:
        from app.database.connection import InsertCounts

        progress = SyncProgress()
        progress.add_slice(1, InsertCounts(), 1, {"high_below_low": 1})
        progress.add_slice(1, InsertCounts(), 2, {"high_below_low": 1, "missing_price": 1})

        assert progress.rejection_reasons == {"high_below_low": 2, "missing_price": 1}


class TestSyncPlanAdvisory:
    def test_heavy_plan_logs_a_warning(self, tmp_path, repos, caplog) -> None:
        symbols = ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD"]
        config = make_config(
            tmp_path, SYMBOLS=",".join(symbols), SYNC_TIMEFRAMES="M1", HISTORY_DAYS="365"
        )
        # 1 440 M1 bars/day x 365 days x 4 symbols = 2 102 400 bars, above the
        # HEAVY_PLAN_BARS threshold.
        series = {("EURUSD", "M1"): series_ending_now(5, step=timedelta(minutes=1))}
        service, _ = build_service(config, repos, series)

        with caplog.at_level(logging.INFO, logger="app.services.history_service"):
            service.sync_all(symbols=symbols, timeframes=["M1"])

        messages = [record.getMessage() for record in caplog.records]
        assert any("large first sync" in message for message in messages), messages

    def test_modest_plan_does_not_warn(self, tmp_path, repos, caplog) -> None:
        config = make_config(tmp_path, SYMBOLS="EURUSD", SYNC_TIMEFRAMES="H1", HISTORY_DAYS="30")
        series = {("EURUSD", "H1"): series_ending_now(5, step=timedelta(hours=1))}
        service, _ = build_service(config, repos, series)

        with caplog.at_level(logging.INFO, logger="app.services.history_service"):
            service.sync_all(symbols=["EURUSD"], timeframes=["H1"])

        messages = [record.getMessage() for record in caplog.records]
        assert any("Plan:" in message for message in messages), messages
        assert not any("large first sync" in message for message in messages), messages

    def test_plan_logs_the_job_count_and_resolution(self, tmp_path, repos, caplog) -> None:
        config = make_config(tmp_path, SYMBOLS="EURUSD,GBPUSD", SYNC_TIMEFRAMES="M15,H1", HISTORY_DAYS="7")
        service, _ = build_service(config, repos, {})

        with caplog.at_level(logging.INFO, logger="app.services.history_service"):
            service.sync_all()

        plan = next(m for m in (r.getMessage() for r in caplog.records) if m.startswith("Plan:"))
        assert "2 symbol(s) x 2 timeframe(s) = 4 job(s)" in plan
        assert "M15/H1" in plan


# ---------------------------------------------------------------------------
# Sync-run audit trail
# ---------------------------------------------------------------------------
class TestSyncRuns:
    def test_successful_run_is_recorded(self, history_env) -> None:
        service, _, _, repos = history_env

        result = service.sync_one("EURUSD", "M15")
        row = repos.sync_runs.recent(1)[0]

        assert row["id"] == result.run_id
        assert row["symbol"] == "EURUSD"
        assert row["timeframe"] == "M15"
        assert row["status"] == STATUS_SUCCESS
        assert row["rows_received"] == 40
        assert row["rows_inserted"] == 40
        assert row["requested_from"] is not None and row["requested_to"] is not None
        assert row["completed_at"] is not None

    def test_unknown_symbol_is_recorded_as_failed(self, history_env) -> None:
        service, _, _, repos = history_env

        result = service.sync_one("NOPE", "M15")
        row = repos.sync_runs.recent(1)[0]

        assert result.status == STATUS_FAILED
        assert "does not exist at this broker" in (result.error or "")
        assert "EURUSDm" in (result.error or ""), "close matches must be surfaced, not silently used"
        assert row["status"] == STATUS_FAILED
        assert "EURUSDm" in (row["error_message"] or "")

    def test_empty_run_is_recorded_as_empty(self, history_env) -> None:
        service, _, _, repos = history_env

        service.sync_one("GBPUSD", "H1")

        assert repos.sync_runs.recent(1)[0]["status"] == STATUS_EMPTY


# ---------------------------------------------------------------------------
# Failure isolation
# ---------------------------------------------------------------------------
class TestFailureIsolation:
    def test_mt5_failure_does_not_stop_other_symbols(self, history_env) -> None:
        _, market, config, repos = history_env
        market.series[("EURUSD", "M15")] = MT5DataError("copy_rates_range failed (MT5 error -2: Invalid params)")
        service = HistoryService(config, StubSymbolService(), market, repos)

        results = service.sync_all()
        by_key = {(result.symbol, result.timeframe): result for result in results}

        assert by_key[("EURUSD", "M15")].status == STATUS_FAILED
        assert "Invalid params" in (by_key[("EURUSD", "M15")].error or "")
        # Every other combination still ran.
        assert by_key[("EURUSD", "H1")].status == STATUS_SUCCESS
        assert by_key[("GBPUSD", "M15")].status == STATUS_SUCCESS
        assert repos.candles.count("EURUSD", "H1") == 40
        assert repos.candles.count("GBPUSD", "M15") == 20

    def test_one_symbol_unknown_does_not_stop_the_rest(self, history_env) -> None:
        _, market, config, repos = history_env
        service = HistoryService(
            config, StubSymbolService({"EURUSD": _SYMBOL_DETAILS["EURUSD"]}), market, repos
        )

        results = service.sync_all(symbols=["EURUSD", "GBPUSD"], timeframes=["M15"])

        assert results[0].status == STATUS_SUCCESS
        assert results[1].status == STATUS_FAILED
        assert repos.sync_runs.count() == 2

    def test_sync_all_covers_every_combination(self, history_env) -> None:
        service, _, _, _ = history_env

        results = service.sync_all(symbols=["EURUSD", "GBPUSD"], timeframes=["M15", "H1"])

        assert [(r.symbol, r.timeframe) for r in results] == [
            ("EURUSD", "M15"),
            ("EURUSD", "H1"),
            ("GBPUSD", "M15"),
            ("GBPUSD", "H1"),
        ]

    def test_progress_callback_is_invoked_for_every_combination(self, history_env) -> None:
        service, _, _, _ = history_env
        seen: list[tuple[str, str]] = []

        service.sync_all(
            symbols=["EURUSD", "GBPUSD"],
            timeframes=["M15"],
            progress=lambda result: seen.append((result.symbol, result.timeframe)),
        )

        assert seen == [("EURUSD", "M15"), ("GBPUSD", "M15")]
