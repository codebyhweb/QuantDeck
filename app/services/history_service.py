"""Historical data synchronization.

Orchestrates one symbol/timeframe at a time:

validate symbol -> choose window -> download -> normalise -> validate ->
store -> analyse gaps -> record the run.

Failure isolation is deliberate (Phase-1 requirement 16): a failure for one
symbol/timeframe records a failed sync run, logs the reason and returns a result
object. It never aborts the remaining work.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Sequence

from app.config import Config
from app.database.connection import InsertCounts
from app.database.repositories import (
    STATUS_EMPTY,
    STATUS_FAILED,
    STATUS_PARTIAL,
    STATUS_SUCCESS,
    Repositories,
)
from app.database.schema import get_metadata, set_metadata
from app.errors import MT5DataError, QuantDeckError
from app.logging_config import get_logger
from app.mt5.market_data import MarketDataService, frame_to_records
from app.mt5.symbols import SymbolDetails, SymbolService
from app.services.validation import (
    find_gaps,
    summarize_gaps,
    unexpected_missing_bars,
    validate_candles,
)
from app.timeframes import normalize_timeframe, timeframe_delta, timeframe_seconds
from app.timeutils import ensure_utc, to_db, utc_now

#: How many already-stored bars an incremental sync re-requests and re-verifies
#: before the newest one. See :meth:`HistoryService._window` for why this is not
#: zero; the short version is that brokers revise the tail of their own history
#: and a hole behind the newest bar is invisible to a strictly forward window.
WINDOW_OVERLAP_BARS = 5

logger = get_logger(__name__)

#: ``sync_all`` calls this after each symbol/timeframe finishes.
ProgressCallback = Callable[["SyncResult"], None]

#: Candles converted, validated and stored per slice.
#:
#: A year of ``M1`` is ~525k bars per symbol. Converting every bar into a Python
#: dict at once costs ~180 MB of transient memory, so the frame is processed in
#: slices: peak memory stays flat no matter how much history a broker returns,
#: and each slice commits its own transaction so progress is incremental.
STORE_SLICE = 10_000

#: Above this many worst-case bars, ``sync-history`` warns before starting.
HEAVY_PLAN_BARS = 1_000_000

#: ``schema_info`` key holding the measured terminal-clock offset, in minutes.
OFFSET_METADATA_KEY = "mt5_server_utc_offset_minutes"

#: Human labels for ``SyncResult.describe`` (all padded to the same width).
_STATUS_LABELS = {
    STATUS_SUCCESS: "OK      ",
    STATUS_PARTIAL: "PARTIAL ",
    STATUS_EMPTY: "EMPTY   ",
    STATUS_FAILED: "FAILED  ",
}


@dataclass(slots=True)
class SyncProgress:
    """Running totals for one symbol/timeframe download.

    Accumulated after *every* stored slice rather than once at the end, so a
    failure part-way through a long download is still recorded accurately in
    ``data_sync_runs``. Reporting zero rows written when thousands had already
    been committed would make the audit trail lie about the database's contents.
    """

    rows_received: int = 0
    counts: InsertCounts = field(default_factory=InsertCounts)
    rows_rejected: int = 0
    rejection_reasons: dict[str, int] = field(default_factory=dict)

    def add_slice(
        self,
        received: int,
        counts: InsertCounts,
        rejected: int,
        reasons: dict[str, int],
    ) -> None:
        """Fold the outcome of one stored slice into the running totals."""
        self.rows_received += received
        self.counts = self.counts + counts
        self.rows_rejected += rejected
        for reason, count in reasons.items():
            self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + count


@dataclass(frozen=True, slots=True)
class SyncResult:
    """Outcome of one symbol/timeframe synchronization."""

    symbol: str
    timeframe: str
    status: str
    requested_from: datetime | None = None
    requested_to: datetime | None = None
    rows_received: int = 0
    rows_inserted: int = 0
    rows_updated: int = 0
    rows_unchanged: int = 0
    rows_rejected: int = 0
    rows_discarded: int = 0
    rejection_reasons: dict[str, int] = field(default_factory=dict)
    gap_count: int = 0
    unexpected_gaps: int = 0
    #: Missing bars NOT explained by a normal market closure. Deliberately
    #: excludes weekend-closure bars so the audit trail cannot overstate holes.
    unexpected_missing_bars: int = 0
    duration_seconds: float = 0.0
    error: str | None = None
    run_id: int | None = None

    @property
    def ok(self) -> bool:
        """True unless the sync failed. ``partial`` still stored its data."""
        return self.status in (STATUS_SUCCESS, STATUS_EMPTY, STATUS_PARTIAL)

    @property
    def broker_symbol(self) -> str:
        return self.symbol

    def describe(self) -> str:
        """One-line human summary for console output."""
        if self.status == STATUS_FAILED:
            return f"{_STATUS_LABELS[STATUS_FAILED]}{self.symbol:<10} {self.timeframe:<4} {self.error}"
        if self.status == STATUS_EMPTY:
            return (
                f"{_STATUS_LABELS[STATUS_EMPTY]}{self.symbol:<10} {self.timeframe:<4} "
                f"no candles returned ({self.duration_seconds:.1f}s)"
            )
        parts = [
            f"{_STATUS_LABELS.get(self.status, 'UNKNOWN ')}{self.symbol:<10} {self.timeframe:<4}",
            f"received={self.rows_received}",
            f"inserted={self.rows_inserted}",
            f"updated={self.rows_updated}",
        ]
        if self.rows_rejected:
            parts.append(f"rejected={self.rows_rejected}")
        if self.rows_discarded:
            parts.append(f"discarded={self.rows_discarded}")
        if self.unexpected_gaps:
            parts.append(f"UNEXPECTED_GAPS={self.unexpected_gaps}")
        parts.append(f"({self.duration_seconds:.1f}s)")
        return " ".join(parts)


class HistoryService:
    """Downloads and stores real MT5 history.

    Depends only on abstractions it actually uses: symbol validation, market data
    retrieval and the repositories. That keeps it unit testable without a live
    terminal (Phase-1 requirement 26).
    """

    def __init__(
        self,
        config: Config,
        symbols: SymbolService,
        market: MarketDataService,
        repositories: Repositories,
    ) -> None:
        self.config = config
        self.symbols = symbols
        self.market = market
        self.repositories = repositories

    # -- public API --------------------------------------------------------
    def sync_all(
        self,
        *,
        symbols: Sequence[str] | None = None,
        timeframes: Sequence[str] | None = None,
        full: bool = False,
        progress: ProgressCallback | None = None,
    ) -> list[SyncResult]:
        """Sync every configured (or overridden) symbol/timeframe combination."""
        symbol_list = [s.strip().upper() for s in (symbols or self.config.symbols)]
        timeframe_list = [
            normalize_timeframe(t) for t in (timeframes or self.config.sync_timeframes)
        ]

        logger.info(
            "History sync starting: %d symbol(s) x %d timeframe(s), mode=%s.",
            len(symbol_list),
            len(timeframe_list),
            "FULL REFRESH" if full else "incremental",
        )
        self._log_plan(symbol_list, timeframe_list, full=full)

        results: list[SyncResult] = []
        for symbol in symbol_list:
            for timeframe in timeframe_list:
                result = self.sync_one(symbol, timeframe, full=full)
                results.append(result)
                if progress is not None:
                    progress(result)

        succeeded = sum(1 for r in results if r.ok)
        logger.info(
            "History sync finished: %d/%d succeeded, %d row(s) inserted, %d row(s) updated.",
            succeeded,
            len(results),
            sum(r.rows_inserted for r in results),
            sum(r.rows_updated for r in results),
        )
        return results

    def sync_one(self, symbol: str, timeframe: str, *, full: bool = False) -> SyncResult:
        """Sync a single symbol/timeframe. Never raises for expected failures."""
        requested = (symbol or "").strip().upper()
        key = normalize_timeframe(timeframe)
        started_at = time.perf_counter()
        run_id: int | None = None
        # Declared before the try so a failure still reports the window it was
        # working on and the rows that were really committed to the database.
        window_start: datetime | None = None
        window_end: datetime | None = None
        progress = SyncProgress()

        logger.info("--- Syncing %s %s (%s) ---", requested, key, "full" if full else "incremental")

        try:
            resolution = self.symbols.resolve(requested)
            if not resolution.ok:
                message = resolution.error or f"Unknown symbol {requested!r}."
                if resolution.suggestions:
                    message += " Close matches at this broker: " + ", ".join(
                        resolution.suggestions
                    )
                logger.error("Symbol validation failed for %s: %s", requested, message)
                run_id = self.repositories.sync_runs.start(requested, key)
                self.repositories.sync_runs.finish(
                    run_id, status=STATUS_FAILED, error_message=message
                )
                return SyncResult(
                    symbol=requested,
                    timeframe=key,
                    status=STATUS_FAILED,
                    error=message,
                    duration_seconds=time.perf_counter() - started_at,
                    run_id=run_id,
                )

            assert resolution.details is not None
            broker_symbol = resolution.details.symbol
            if resolution.selection_performed:
                logger.info(
                    "%s was hidden in Market Watch and has been selected as %s.",
                    requested,
                    broker_symbol,
                )
            self._record_symbol(resolution.details)

            window_start, window_end = self._window(broker_symbol, key, full=full)
            run_id = self.repositories.sync_runs.start(
                broker_symbol, key, requested_from=window_start, requested_to=window_end
            )

            # Resolve the terminal clock offset before downloading. MT5 stamps
            # everything with broker server time, so this must be known to request
            # the right window and to store true UTC. Doing it here (after the run
            # row exists) means a failure is still recorded in data_sync_runs.
            self._resolve_server_offset(broker_symbol)

            frame = self.market.fetch_candles(broker_symbol, key, window_start, window_end)
            self._store_frame(broker_symbol, key, frame, progress)

            gap_count, unexpected_gaps, unexpected_bars = self._analyse_gaps(
                broker_symbol, key, window_start, window_end
            )

            error_message = None
            if progress.rows_rejected:
                error_message = (
                    f"{progress.rows_rejected} candle(s) rejected by validation: "
                    + ", ".join(
                        f"{reason}={count}"
                        for reason, count in sorted(progress.rejection_reasons.items())
                    )
                )
            if progress.counts.discarded:
                discarded_note = (
                    f"{progress.counts.discarded} candle(s) were discarded by database "
                    "constraints despite passing validation - this indicates a "
                    "validation bug."
                )
                logger.error("%s %s: %s", broker_symbol, key, discarded_note)
                error_message = f"{error_message}; {discarded_note}" if error_message else discarded_note

            # A sync that dropped rows is NOT a clean success. Recording it as
            # ``partial`` lets a future phase find every such run with one query
            # instead of having to parse free text out of error_message.
            if not progress.rows_received:
                status = STATUS_EMPTY
            elif progress.rows_rejected or progress.counts.discarded:
                status = STATUS_PARTIAL
            else:
                status = STATUS_SUCCESS

            self.repositories.sync_runs.finish(
                run_id,
                status=status,
                rows_received=progress.rows_received,
                rows_inserted=progress.counts.inserted,
                rows_updated=progress.counts.updated,
                error_message=error_message,
            )

            result = SyncResult(
                symbol=broker_symbol,
                timeframe=key,
                status=status,
                requested_from=window_start,
                requested_to=window_end,
                rows_received=progress.rows_received,
                rows_inserted=progress.counts.inserted,
                rows_updated=progress.counts.updated,
                rows_unchanged=progress.counts.unchanged,
                rows_rejected=progress.rows_rejected,
                rows_discarded=progress.counts.discarded,
                rejection_reasons=dict(progress.rejection_reasons),
                gap_count=gap_count,
                unexpected_gaps=unexpected_gaps,
                unexpected_missing_bars=unexpected_bars,
                duration_seconds=time.perf_counter() - started_at,
                run_id=run_id,
            )
            logger.info("%s", result.describe())
            if status == STATUS_PARTIAL:
                logger.warning(
                    "%s %s: completed with %d rejected and %d discarded candle(s); "
                    "some retrieved data was NOT stored. Check the log for reasons.",
                    broker_symbol,
                    key,
                    progress.rows_rejected,
                    progress.counts.discarded,
                )
            if unexpected_gaps:
                logger.warning(
                    "%s %s: %d gap(s) outside normal market closures, covering %d "
                    "missing bar(s). Run 'python main.py gaps %s %s' for details.",
                    broker_symbol,
                    key,
                    unexpected_gaps,
                    unexpected_bars,
                    broker_symbol,
                    key,
                )
            return result

        except QuantDeckError as exc:
            logger.error("Sync failed for %s %s: %s", requested, key, exc)
            logger.debug("Sync failure detail", exc_info=True)
            return self._failed_result(
                symbol=requested,
                timeframe=key,
                message=str(exc),
                started_at=started_at,
                run_id=run_id,
                window_start=window_start,
                window_end=window_end,
                progress=progress,
            )

        except Exception as exc:  # unexpected: log the traceback, keep going
            logger.exception("Unexpected failure while syncing %s %s.", requested, key)
            return self._failed_result(
                symbol=requested,
                timeframe=key,
                message=f"{type(exc).__name__}: {exc}",
                started_at=started_at,
                run_id=run_id,
                window_start=window_start,
                window_end=window_end,
                progress=progress,
            )

    # -- internals ---------------------------------------------------------
    def _failed_result(
        self,
        *,
        symbol: str,
        timeframe: str,
        message: str,
        started_at: float,
        run_id: int | None,
        window_start: datetime | None,
        window_end: datetime | None,
        progress: SyncProgress,
    ) -> SyncResult:
        """Close the run as failed and report whatever was already committed.

        A sync can fail after several slices have been written (for example if
        MT5 drops mid-download). Those rows ARE in the database, so the audit
        trail must say so rather than reporting zero.
        """
        self._record_failure(run_id, symbol, timeframe, message, progress, window_start, window_end)
        return SyncResult(
            symbol=symbol,
            timeframe=timeframe,
            status=STATUS_FAILED,
            requested_from=window_start,
            requested_to=window_end,
            rows_received=progress.rows_received,
            rows_inserted=progress.counts.inserted,
            rows_updated=progress.counts.updated,
            rows_unchanged=progress.counts.unchanged,
            rows_rejected=progress.rows_rejected,
            rows_discarded=progress.counts.discarded,
            rejection_reasons=dict(progress.rejection_reasons),
            error=message,
            duration_seconds=time.perf_counter() - started_at,
            run_id=run_id,
        )

    def _record_failure(
        self,
        run_id: int | None,
        symbol: str,
        timeframe: str,
        message: str,
        progress: SyncProgress,
        window_start: datetime | None,
        window_end: datetime | None,
    ) -> None:
        """Write the failed run row, including any rows already stored."""
        if run_id is None:
            return
        if progress.rows_received:
            logger.warning(
                "%s %s: %d candle(s) were already stored before the failure; "
                "the sync run records them so the audit trail matches the database.",
                symbol,
                timeframe,
                progress.counts.inserted + progress.counts.updated,
            )
        try:
            self.repositories.sync_runs.finish(
                run_id,
                status=STATUS_FAILED,
                rows_received=progress.rows_received,
                rows_inserted=progress.counts.inserted,
                rows_updated=progress.counts.updated,
                error_message=message,
            )
        except QuantDeckError:
            logger.error("Could not record the failed run for %s %s.", symbol, timeframe)

    def _log_plan(
        self, symbols: Sequence[str], timeframes: Sequence[str], *, full: bool
    ) -> None:
        """Log the download plan, and warn before a large job starts.

        A year of ``M1`` over several symbols is millions of bars, and broker demo
        servers usually keep far less than that. The operator should see the size
        of the job before it runs, not only in the summary afterwards.
        """
        total_bars = 0
        for timeframe in timeframes:
            bars_per_day = 86_400 // timeframe_seconds(timeframe)
            total_bars += bars_per_day * self.config.history_days * len(symbols)

        logger.info(
            "Plan: %d symbol(s) x %d timeframe(s) = %d job(s), %s resolution over "
            "%d day(s); worst case ~%s bar(s) if the broker has full history.",
            len(symbols),
            len(timeframes),
            len(symbols) * len(timeframes),
            "/".join(timeframes),
            self.config.history_days,
            f"{total_bars:,}",
        )
        if full:
            logger.info("Full refresh requested: stored data is ignored and the whole window is re-requested (uniqueness still enforced).")
        if total_bars > HEAVY_PLAN_BARS:
            logger.warning(
                "This is a large first sync (~%s bars). Brokers often keep far less "
                "'M1' history than requested, in which case many windows come back "
                "empty - that is reported, never invented. Reduce HISTORY_DAYS, "
                "SYMBOLS or SYNC_TIMEFRAMES if it is more than you need.",
                f"{total_bars:,}",
            )

    def _store_frame(
        self,
        symbol: str,
        timeframe: str,
        frame,
        progress: SyncProgress,
        *,
        slice_size: int | None = None,
    ) -> None:
        """Validate and store a downloaded frame in bounded slices.

        Slicing keeps peak memory flat for large downloads and commits each slice
        separately, so a long sync makes visible progress instead of one giant
        transaction at the end. Totals accumulate into *progress* after every
        slice, so a failure midway is still reported accurately.
        """
        if frame.empty:
            return

        size = max(1, int(slice_size or STORE_SLICE))
        for offset in range(0, len(frame), size):
            records = frame_to_records(frame.iloc[offset : offset + size])
            validation = validate_candles(records)
            counts = self.repositories.candles.upsert_many(
                symbol, timeframe, validation.valid
            )
            progress.add_slice(
                len(records), counts, validation.rejected, validation.reason_counts()
            )

    def _window(
        self, symbol: str, timeframe: str, *, full: bool
    ) -> tuple[datetime, datetime]:
        """Choose the download window.

        Incremental mode starts a few bars *before* the newest stored candle, for
        two reasons that both come from the same measurement: a broker can revise
        the tail of its own history, and a bar can be captured while it is still
        forming.

        * The last candle MT5 returns is usually still forming, so re-fetching it
          is what turns a provisional closing price into the real one.
        * A hole or a stale value *behind* the newest candle would never be
          re-requested by a strictly forward window. That is not hypothetical: an
          XAUUSD bar whose close the broker later revised sat uncorrected while
          the sync reported success, and two bars the broker had were missing,
          because neither was inside the window the incremental sync requested.
          Only ``--full`` repaired them.

        :data:`WINDOW_OVERLAP_BARS` makes the tail self-healing instead. It is
        deliberately small: re-verifying a few bars costs almost nothing, whereas
        re-requesting the whole history on every run does not scale. Deep history
        still needs ``--full``, which re-downloads and then repairs it.
        """
        end = utc_now()
        latest = None if full else self.repositories.candles.latest_timestamp(symbol, timeframe)

        if latest is None:
            start = end - timedelta(days=self.config.history_days)
            logger.info(
                "%s %s: no stored candles, requesting %d days of history.",
                symbol,
                timeframe,
                self.config.history_days,
            )
        else:
            step = timeframe_delta(normalize_timeframe(timeframe))
            start = ensure_utc(latest) - step * WINDOW_OVERLAP_BARS
            logger.info(
                "%s %s: stored data ends at %s UTC, re-verifying the last %d bar(s) "
                "and requesting anything newer.",
                symbol,
                timeframe,
                ensure_utc(latest).strftime("%Y-%m-%d %H:%M:%S"),
                WINDOW_OVERLAP_BARS,
            )
        return start, end

    def _analyse_gaps(
        self, symbol: str, timeframe: str, start: datetime, end: datetime
    ) -> tuple[int, int, int]:
        """Gap analysis over the stored candles inside the synced window.

        Returns ``(gap_count, unexpected_count, unexpected_missing_bars)``. The
        bar count deliberately excludes expected weekend closures, so the value
        reported to the operator is the amount of data genuinely missing.
        """
        try:
            timestamps = self.repositories.candles.timestamps(
                symbol, timeframe, start=start, end=end
            )
            gaps = find_gaps(timestamps, timeframe)
            gap_count, unexpected_count, _ = summarize_gaps(gaps)
            return gap_count, unexpected_count, unexpected_missing_bars(gaps)
        except QuantDeckError as exc:
            logger.warning("Gap analysis failed for %s %s: %s", symbol, timeframe, exc)
            return (0, 0, 0)

    def _record_symbol(self, details: SymbolDetails) -> None:
        """Store/refresh the broker metadata for a symbol being synced.

        ``candles`` and ``db-status`` render prices using the stored ``digits``,
        so the ``market_symbols`` row must exist even when the operator never ran
        ``python main.py symbols``. A failure here is logged, not raised: the sync
        itself is already valid at this point.
        """
        try:
            self.repositories.symbols.upsert_many([asdict(details)])
        except QuantDeckError as exc:
            logger.warning("Could not record metadata for %s: %s", details.symbol, exc)

    def _resolve_server_offset(self, symbol: str) -> timedelta:
        """Determine the terminal's lead over UTC, then persist it.

        Preference order: a configured value (handled inside the market service),
        a fresh measurement, then a previously stored measurement. The stored
        value matters because a closed market makes a fresh measurement
        impossible, and guessing would mis-stamp every candle in the database.
        """
        try:
            offset = self.market.server_utc_offset(symbol)
        except MT5DataError:
            stored = get_metadata(self.repositories.db, OFFSET_METADATA_KEY)
            if stored is None:
                raise
            try:
                offset = timedelta(minutes=int(stored))
            except (TypeError, ValueError):
                raise
            self.market.set_server_offset(offset)
            logger.warning(
                "Could not measure the MT5 server clock offset (the market is likely "
                "closed); reusing the stored value of %+.2f h. Set "
                "MT5_SERVER_UTC_OFFSET in .env to make this explicit.",
                offset.total_seconds() / 3600,
            )

        self._record_server_offset(offset)
        return offset

    def _record_server_offset(self, offset: timedelta) -> None:
        """Persist the terminal-clock offset so the timestamps are auditable.

        Without this, a future phase reading ``candles`` could not tell how the
        UTC values were derived, nor notice if the broker changed its clock at a
        DST boundary. Non-fatal: the sync is still correct.
        """
        try:
            set_metadata(
                self.repositories.db,
                OFFSET_METADATA_KEY,
                str(int(offset.total_seconds() // 60)),
            )
            set_metadata(
                self.repositories.db,
                "mt5_server_utc_offset_measured_at",
                to_db(utc_now()) or "",
            )
        except QuantDeckError as exc:
            logger.warning("Could not record the server clock offset: %s", exc)


__all__ = [
    "HEAVY_PLAN_BARS",
    "HistoryService",
    "OFFSET_METADATA_KEY",
    "ProgressCallback",
    "STORE_SLICE",
    "SyncProgress",
    "SyncResult",
]
