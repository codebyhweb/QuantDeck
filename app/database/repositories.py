"""Repositories: every SQL statement QuantDeck runs lives here.

Keeping SQL in one module means the services stay free of query strings and the
schema stays verifiable in one place. Repositories accept and return plain
Python values (datetimes in, datetimes out) so no other layer needs to know how
timestamps are persisted.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Iterator, Mapping, Sequence
from uuid import uuid4

from app.database.connection import Database, InsertCounts
from app.errors import DatabaseError
from app.learning.repository import LearningRepository
from app.logging_config import get_logger
from app.signals.models import STATUS_GENERATED
from app.timeutils import from_db, to_db, utc_now

logger = get_logger(__name__)

#: Values written to ``data_sync_runs.status``.
#:
#: ``partial`` exists so a future phase can find, with one query, every sync that
#: dropped rows. Without it the only signal would be free text in
#: ``error_message``, which is not queryable and easy to overlook.
STATUS_RUNNING = "running"
STATUS_SUCCESS = "success"
STATUS_EMPTY = "empty"
STATUS_PARTIAL = "partial"
STATUS_FAILED = "failed"

#: Rows per INSERT batch. Big enough to be fast, small enough to keep the
#: progress granularity and the transaction size sane.
DEFAULT_CHUNK_SIZE = 2_000


def _chunks(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


# ---------------------------------------------------------------------------
# market_symbols
# ---------------------------------------------------------------------------
_SYMBOL_COLUMNS = (
    "symbol",
    "description",
    "base_currency",
    "quote_currency",
    "currency_base",
    "currency_profit",
    "digits",
    "point",
    "trade_tick_size",
    "trade_tick_value",
    "volume_min",
    "volume_max",
    "volume_step",
    "is_visible",
    "is_selected",
    "last_updated_at",
)

_SYMBOL_UPSERT = f"""
INSERT INTO market_symbols ({", ".join(_SYMBOL_COLUMNS)})
VALUES ({", ".join("?" * len(_SYMBOL_COLUMNS))})
ON CONFLICT(symbol) DO UPDATE SET
    description      = excluded.description,
    base_currency    = excluded.base_currency,
    quote_currency   = excluded.quote_currency,
    currency_base    = excluded.currency_base,
    currency_profit  = excluded.currency_profit,
    digits           = excluded.digits,
    point            = excluded.point,
    trade_tick_size  = excluded.trade_tick_size,
    trade_tick_value = excluded.trade_tick_value,
    volume_min       = excluded.volume_min,
    volume_max       = excluded.volume_max,
    volume_step      = excluded.volume_step,
    is_visible       = excluded.is_visible,
    is_selected      = excluded.is_selected,
    last_updated_at  = excluded.last_updated_at
"""


class SymbolRepository:
    """Reads and writes the ``market_symbols`` table."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def upsert_many(self, symbols: Iterable[Mapping[str, Any]]) -> int:
        """Insert or refresh symbol metadata. Returns the number of rows written."""
        now = to_db(utc_now())
        rows: list[tuple[Any, ...]] = []
        for symbol in symbols:
            row = dict(symbol)
            row.setdefault("last_updated_at", now)
            rows.append(
                (
                    row.get("symbol"),
                    row.get("description"),
                    row.get("base_currency"),
                    row.get("quote_currency"),
                    row.get("currency_base"),
                    row.get("currency_profit"),
                    row.get("digits"),
                    row.get("point"),
                    row.get("trade_tick_size"),
                    row.get("trade_tick_value"),
                    row.get("volume_min"),
                    row.get("volume_max"),
                    row.get("volume_step"),
                    int(bool(row.get("is_visible", False))),
                    int(bool(row.get("is_selected", False))),
                    row.get("last_updated_at"),
                )
            )

        if not rows:
            return 0

        with self.db.transaction():
            self.db.executemany(_SYMBOL_UPSERT, rows)
        logger.debug("Upserted %d symbol row(s).", len(rows))
        return len(rows)

    def get(self, symbol: str) -> sqlite3.Row | None:
        return self.db.query_one("SELECT * FROM market_symbols WHERE symbol = ?", (symbol,))

    def list_all(self, *, only_selected: bool = False) -> list[sqlite3.Row]:
        sql = "SELECT * FROM market_symbols"
        if only_selected:
            sql += " WHERE is_selected = 1"
        sql += " ORDER BY symbol"
        return self.db.query(sql)

    def count(self) -> int:
        return int(self.db.scalar("SELECT COUNT(*) FROM market_symbols", default=0))

    def delete(self, symbol: str) -> int:
        cursor = self.db.execute("DELETE FROM market_symbols WHERE symbol = ?", (symbol,))
        return int(cursor.rowcount or 0)


# ---------------------------------------------------------------------------
# candles
# ---------------------------------------------------------------------------
_CANDLE_INSERT = """
INSERT OR IGNORE INTO candles
    (symbol, timeframe, timestamp, open, high, low, close, tick_volume, spread, real_volume, created_at)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_CANDLE_UPDATE = """
UPDATE candles
   SET open = ?, high = ?, low = ?, close = ?, tick_volume = ?, spread = ?, real_volume = ?
 WHERE symbol = ? AND timeframe = ? AND timestamp = ?
"""


@dataclass(frozen=True, slots=True)
class CandleRow:
    """A candle as returned from storage (timestamps are aware UTC)."""

    symbol: str
    timeframe: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    tick_volume: int
    spread: int
    real_volume: int
    created_at: datetime | None = None

    @classmethod
    def from_sql(cls, row: sqlite3.Row) -> "CandleRow":
        timestamp = from_db(row["timestamp"])
        assert timestamp is not None  # NOT NULL column
        return cls(
            symbol=row["symbol"],
            timeframe=row["timeframe"],
            timestamp=timestamp,
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            tick_volume=int(row["tick_volume"]),
            spread=int(row["spread"]),
            real_volume=int(row["real_volume"]),
            created_at=from_db(row["created_at"]),
        )


class CandleRepository:
    """Reads and writes the ``candles`` table."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # -- writes ------------------------------------------------------------
    def upsert_many(
        self,
        symbol: str,
        timeframe: str,
        records: Sequence[Mapping[str, Any]],
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> InsertCounts:
        """Insert new candles and refresh changed ones.

        Duplicate prevention is threefold: rows repeated *within* the batch are
        collapsed, the ``UNIQUE (symbol, timeframe, timestamp)`` constraint plus
        an explicit comparison against the stored values stops any re-insert, and
        ``INSERT OR IGNORE`` is the final backstop. A candle whose values are
        identical to what is already stored is left completely untouched
        (``unchanged``), so re-running a sync never rewrites history - except for
        the one case where rewriting is correct: the most recent candle, which may
        have been fetched while still forming and is therefore re-fetched and
        updated on the next sync.
        """
        if not records:
            return InsertCounts()

        ordered = self._deduplicate(records, symbol, timeframe)
        created_at = to_db(utc_now())
        totals = InsertCounts()

        for batch in _chunks(ordered, chunk_size):
            first = to_db(batch[0]["timestamp"])
            last = to_db(batch[-1]["timestamp"])
            existing = self._existing_in_range(symbol, timeframe, first, last)

            insert_params: list[tuple[Any, ...]] = []
            update_params: list[tuple[Any, ...]] = []
            unchanged = 0

            for record in batch:
                key = to_db(record["timestamp"])
                values = (
                    float(record["open"]),
                    float(record["high"]),
                    float(record["low"]),
                    float(record["close"]),
                    int(record["tick_volume"]),
                    int(record["spread"]),
                    int(record["real_volume"]),
                )
                previous = existing.get(key)
                if previous is None:
                    insert_params.append((symbol, timeframe, key, *values, created_at))
                elif previous != values:
                    # Reorder for the UPDATE statement's parameter list.
                    update_params.append((*values, symbol, timeframe, key))
                else:
                    unchanged += 1

            with self.db.transaction():
                # total_changes gives the rows really written: INSERT OR IGNORE
                # skips rows the database refuses, so counting the parameters
                # would overstate the result.
                before = self.db.total_changes
                if insert_params:
                    self.db.executemany(_CANDLE_INSERT, insert_params)
                inserted = self.db.total_changes - before

                before = self.db.total_changes
                if update_params:
                    self.db.executemany(_CANDLE_UPDATE, update_params)
                updated = self.db.total_changes - before

            discarded = len(insert_params) - inserted
            if discarded:
                # Reachable only if a row violates a CHECK/NOT NULL constraint
                # that Python-side validation did not already reject. Reported
                # rather than raised so one bad row cannot abort a long sync.
                logger.warning(
                    "%s %s: %d candle(s) were discarded by database constraints "
                    "despite passing validation. This indicates a validation bug.",
                    symbol,
                    timeframe,
                    discarded,
                )

            totals = totals + InsertCounts(
                inserted=inserted,
                updated=updated,
                unchanged=unchanged,
                discarded=discarded,
            )

        logger.info(
            "%s %s: %d inserted, %d updated, %d unchanged%s.",
            symbol,
            timeframe,
            totals.inserted,
            totals.updated,
            totals.unchanged,
            f", {totals.discarded} discarded" if totals.discarded else "",
        )
        return totals

    @staticmethod
    def _deduplicate(
        records: Sequence[Mapping[str, Any]], symbol: str, timeframe: str
    ) -> list[Mapping[str, Any]]:
        """Collapse repeated timestamps inside one batch, keeping the last copy.

        Chunked downloads overlap on their boundaries and a broker occasionally
        returns a bar twice. Keeping the *last* occurrence preserves the more
        complete value, and collapsing the duplicates before counting is what
        makes ``InsertCounts`` truthful.
        """
        ordered = sorted(records, key=lambda record: record["timestamp"])
        if len({record["timestamp"] for record in ordered}) == len(ordered):
            return ordered

        unique: dict[Any, Mapping[str, Any]] = {}
        for record in ordered:
            unique[record["timestamp"]] = record
        logger.debug(
            "%s %s: collapsed %d duplicate timestamp(s) inside the batch.",
            symbol,
            timeframe,
            len(ordered) - len(unique),
        )
        return sorted(unique.values(), key=lambda record: record["timestamp"])

    def _existing_in_range(
        self, symbol: str, timeframe: str, first: str | None, last: str | None
    ) -> dict[str, tuple[float, float, float, float, int, int, int]]:
        rows = self.db.query(
            """
            SELECT timestamp, open, high, low, close, tick_volume, spread, real_volume
              FROM candles
             WHERE symbol = ? AND timeframe = ? AND timestamp BETWEEN ? AND ?
            """,
            (symbol, timeframe, first, last),
        )
        return {
            row["timestamp"]: (
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                int(row["tick_volume"]),
                int(row["spread"]),
                int(row["real_volume"]),
            )
            for row in rows
        }

    # -- reads -------------------------------------------------------------
    def count(self, symbol: str | None = None, timeframe: str | None = None) -> int:
        sql = "SELECT COUNT(*) FROM candles"
        clauses: list[str] = []
        params: list[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        return int(self.db.scalar(sql, tuple(params), default=0))

    def latest_timestamp(self, symbol: str, timeframe: str) -> datetime | None:
        value = self.db.scalar(
            "SELECT MAX(timestamp) FROM candles WHERE symbol = ? AND timeframe = ?",
            (symbol, timeframe),
        )
        return from_db(value)

    def earliest_timestamp(self, symbol: str, timeframe: str) -> datetime | None:
        value = self.db.scalar(
            "SELECT MIN(timestamp) FROM candles WHERE symbol = ? AND timeframe = ?",
            (symbol, timeframe),
        )
        return from_db(value)

    def latest_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 20,
        *,
        as_of: datetime | None = None,
    ) -> list[CandleRow]:
        """The *limit* most recent candles, returned oldest-first.

        ``as_of`` bounds the read to candles that had opened at or before that
        instant. That bound is what makes a past signal reproducible. Without it
        the query returns the newest ``limit`` bars in the table, so once enough
        newer candles have arrived the window no longer covers the candle being
        replayed - the analysis either fails with "no closed candle" or silently
        runs against a different slice of history. Found by the Phase-2
        adversarial audit while testing re-analysis of an older candle.
        """
        sql = (
            "SELECT * FROM (\n"
            "    SELECT * FROM candles\n"
            "     WHERE symbol = ? AND timeframe = ?\n"
        )
        params: list[Any] = [symbol, timeframe]
        if as_of is not None:
            sql += "       AND timestamp <= ?\n"
            params.append(to_db(as_of))
        sql += "     ORDER BY timestamp DESC\n     LIMIT ?\n) ORDER BY timestamp ASC"
        params.append(int(limit))

        rows = self.db.query(sql, tuple(params))
        return [CandleRow.from_sql(row) for row in rows]

    def timestamps(
        self,
        symbol: str,
        timeframe: str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[datetime]:
        """Stored candle timestamps in ascending order (gap detection input)."""
        sql = "SELECT timestamp FROM candles WHERE symbol = ? AND timeframe = ?"
        params: list[Any] = [symbol, timeframe]
        if start is not None:
            sql += " AND timestamp >= ?"
            params.append(to_db(start))
        if end is not None:
            sql += " AND timestamp <= ?"
            params.append(to_db(end))
        sql += " ORDER BY timestamp ASC"
        return [
            parsed
            for parsed in (from_db(row["timestamp"]) for row in self.db.query(sql, tuple(params)))
            if parsed is not None
        ]

    def summary(self) -> list[sqlite3.Row]:
        """Per symbol/timeframe totals plus the stored range."""
        return self.db.query(
            """
            SELECT symbol,
                   timeframe,
                   COUNT(*)      AS candles,
                   MIN(timestamp) AS first_timestamp,
                   MAX(timestamp) AS last_timestamp
              FROM candles
             GROUP BY symbol, timeframe
             ORDER BY symbol, timeframe
            """
        )

    def latest_overall(self) -> sqlite3.Row | None:
        return self.db.query_one(
            """
            SELECT symbol, timeframe, timestamp
              FROM candles
             ORDER BY timestamp DESC
             LIMIT 1
            """
        )

    def symbol_timeframes(self) -> list[tuple[str, str]]:
        rows = self.db.query(
            "SELECT DISTINCT symbol, timeframe FROM candles ORDER BY symbol, timeframe"
        )
        return [(row["symbol"], row["timeframe"]) for row in rows]


# ---------------------------------------------------------------------------
# market_ticks
# ---------------------------------------------------------------------------
_TICK_UPSERT = """
INSERT INTO market_ticks
    (symbol, timestamp, bid, ask, last, volume, time_msc, flags, volume_real, received_at)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(symbol, time_msc) DO UPDATE SET
    timestamp   = excluded.timestamp,
    bid         = excluded.bid,
    ask         = excluded.ask,
    last        = excluded.last,
    volume      = excluded.volume,
    flags       = excluded.flags,
    volume_real = excluded.volume_real,
    received_at = excluded.received_at
"""


class TickRepository:
    """Stores real-time tick snapshots (bounded, de-duplicated)."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save(self, symbol: str, tick: Mapping[str, Any]) -> None:
        """Persist one tick snapshot. A repeated ``time_msc`` updates in place.

        Returns nothing deliberately: ``cursor.lastrowid`` is not meaningful for
        an ``ON CONFLICT DO UPDATE`` (it is only set for a real insert), and
        handing callers a misleading row id is worse than returning nothing.
        """
        received_at = to_db(tick.get("received_at") or utc_now())
        timestamp = to_db(tick.get("timestamp"))
        with self.db.transaction():
            self.db.execute(
                _TICK_UPSERT,
                (
                    symbol,
                    timestamp,
                    tick.get("bid"),
                    tick.get("ask"),
                    tick.get("last"),
                    tick.get("volume"),
                    tick.get("time_msc"),
                    tick.get("flags"),
                    tick.get("volume_real"),
                    received_at,
                ),
            )

    def latest(self, symbol: str) -> sqlite3.Row | None:
        return self.db.query_one(
            "SELECT * FROM market_ticks WHERE symbol = ? ORDER BY received_at DESC, id DESC LIMIT 1",
            (symbol,),
        )

    def count(self, symbol: str | None = None) -> int:
        if symbol:
            return int(
                self.db.scalar(
                    "SELECT COUNT(*) FROM market_ticks WHERE symbol = ?", (symbol,), default=0
                )
            )
        return int(self.db.scalar("SELECT COUNT(*) FROM market_ticks", default=0))

    def prune(self, symbol: str, *, keep: int) -> int:
        """Keep only the newest *keep* snapshots for *symbol*.

        Bounds growth during repeated ``tick --store`` runs without deleting the
        evidence that the data was real.
        """
        keep = max(0, int(keep))
        cursor = self.db.execute(
            """
            DELETE FROM market_ticks
             WHERE symbol = ?
               AND id NOT IN (
                   SELECT id FROM market_ticks
                    WHERE symbol = ?
                    ORDER BY received_at DESC, id DESC
                    LIMIT ?
               )
            """,
            (symbol, symbol, keep),
        )
        return int(cursor.rowcount or 0)


# ---------------------------------------------------------------------------
# data_sync_runs
# ---------------------------------------------------------------------------
class SyncRunRepository:
    """Audit trail for every synchronization attempt (Phase-1 requirement 9)."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def start(
        self,
        symbol: str,
        timeframe: str,
        *,
        requested_from: datetime | None = None,
        requested_to: datetime | None = None,
    ) -> int:
        """Open a run row with status ``running`` and return its id."""
        with self.db.transaction():
            cursor = self.db.execute(
                """
                INSERT INTO data_sync_runs
                    (symbol, timeframe, requested_from, requested_to, status, started_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    timeframe,
                    to_db(requested_from),
                    to_db(requested_to),
                    STATUS_RUNNING,
                    to_db(utc_now()),
                ),
            )
        return int(cursor.lastrowid or 0)

    def finish(
        self,
        run_id: int,
        *,
        status: str,
        rows_received: int = 0,
        rows_inserted: int = 0,
        rows_updated: int = 0,
        error_message: str | None = None,
    ) -> None:
        """Close a run row with its outcome."""
        with self.db.transaction():
            self.db.execute(
                """
                UPDATE data_sync_runs
                   SET status = ?,
                       rows_received = ?,
                       rows_inserted = ?,
                       rows_updated = ?,
                       error_message = ?,
                       completed_at = ?
                 WHERE id = ?
                """,
                (
                    status,
                    int(rows_received),
                    int(rows_inserted),
                    int(rows_updated),
                    error_message,
                    to_db(utc_now()),
                    int(run_id),
                ),
            )

    def recent(self, limit: int = 20) -> list[sqlite3.Row]:
        return self.db.query(
            "SELECT * FROM data_sync_runs ORDER BY id DESC LIMIT ?", (int(limit),)
        )

    def last_successful_completion(self, symbol: str, timeframe: str) -> datetime | None:
        """When the most recent usable sync for this symbol/timeframe finished.

        Used to answer "were this bar's stored values fetched after it closed?".
        A candle can be captured by a sync while it is still forming, in which
        case its high/low/close are partial; the row is later refreshed by another
        sync, but ``created_at`` is not updated, so the row itself cannot tell you.
        The audit trail can: a sync that completed at or after the bar's close time
        must have fetched the finished bar.

        Runs with status ``failed`` did not complete and are excluded.

        An ``empty`` run fetched nothing at all, so it cannot have refreshed the
        bar either and is excluded as well: only a run that reported storing
        candles proves the bar was re-read.
        """
        value = self.db.scalar(
            "SELECT MAX(completed_at) FROM data_sync_runs "
            "WHERE symbol = ? AND timeframe = ? AND status IN (?, ?) "
            "AND completed_at IS NOT NULL",
            (symbol, timeframe, STATUS_SUCCESS, STATUS_PARTIAL),
        )
        return from_db(value)

    def count(self) -> int:
        return int(self.db.scalar("SELECT COUNT(*) FROM data_sync_runs", default=0))

    def status_counts(self) -> list[sqlite3.Row]:
        return self.db.query(
            "SELECT status, COUNT(*) AS runs FROM data_sync_runs GROUP BY status ORDER BY status"
        )


# ---------------------------------------------------------------------------
# signals
# ---------------------------------------------------------------------------
_SIGNAL_COLUMNS: tuple[str, ...] = (
    "uuid",
    "symbol",
    "timeframe",
    "strategy_name",
    "strategy_version",
    "signal_type",
    "signal_score",
    "candle_timestamp",
    "generated_at",
    "reference_entry_price",
    "stop_loss",
    "take_profit",
    "risk_reward_ratio",
    "atr",
    "rsi",
    "macd",
    "macd_signal",
    "macd_histogram",
    "adx",
    "ema20",
    "ema50",
    "ema200",
    "h4_trend",
    "h1_trend",
    "m15_trend",
    "market_structure",
    "nearest_support",
    "nearest_resistance",
    "spread",
    "explanation",
    "context_json",
    "status",
)

#: ``INSERT OR IGNORE`` is what makes a stored signal immutable: a second call for
#: the same (symbol, timeframe, strategy, candle) leaves the existing row exactly
#: as it was rather than rewriting its score with newer data (requirement 48).
_SIGNAL_INSERT = f"""
INSERT OR IGNORE INTO signals ({', '.join(_SIGNAL_COLUMNS)})
VALUES ({', '.join('?' * len(_SIGNAL_COLUMNS))})
"""

#: Identity of a signal, matching the table's UNIQUE constraint.
_SIGNAL_IDENTITY = (
    "SELECT * FROM signals WHERE symbol = ? AND timeframe = ? "
    "AND strategy_name = ? AND candle_timestamp = ?"
)


@dataclass(frozen=True, slots=True)
class SignalSaveResult:
    """Outcome of persisting one signal.

    ``created`` distinguishes "this signal was new" from "this candle already had
    a signal", which is the difference between a scan finding something and a
    scan re-running over the same closed candle (requirement 38).
    """

    row_id: int
    created: bool
    uuid: str


def _signal_time(value: Any) -> Any:
    """Normalise a signal timestamp for storage.

    Datetimes become UTC text; ``None`` and strings pass through unchanged. This
    matters: binding a live ``datetime`` object hands it to sqlite3's deprecated
    default adapter, which warns today and will be removed in a future Python.
    """
    if value is None or isinstance(value, str):
        return value
    return to_db(value)


class SignalRepository:
    """Reads and writes the Phase-2 ``signals`` journal."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # -- writes ------------------------------------------------------------
    def save(self, record: Mapping[str, Any]) -> SignalSaveResult:
        """Persist a signal, ignoring an existing row for the same candle.

        Returns whether the row was newly created. Never updates: immutability is
        the point (requirements 38, 39, 48).
        """
        values = dict(record)
        values.setdefault("uuid", str(uuid4()))
        values.setdefault("status", STATUS_GENERATED)
        values["candle_timestamp"] = _signal_time(values.get("candle_timestamp"))
        values["generated_at"] = _signal_time(values.get("generated_at") or utc_now())

        params = tuple(values.get(column) for column in _SIGNAL_COLUMNS)

        with self.db.transaction():
            before = self.db.total_changes
            cursor = self.db.execute(_SIGNAL_INSERT, params)
            created = (self.db.total_changes - before) == 1
            row_id = int(cursor.lastrowid or 0)

        if created:
            return SignalSaveResult(row_id=row_id, created=True, uuid=str(values["uuid"]))

        existing = self.find(
            str(values.get("symbol")),
            str(values.get("timeframe")),
            str(values.get("strategy_name")),
            values.get("candle_timestamp"),
        )
        if existing is None:  # pragma: no cover - only reachable on a corrupt database
            raise DatabaseError(
                "A signal insert was ignored but no matching row could be found."
            )
        return SignalSaveResult(
            row_id=int(existing["id"]), created=False, uuid=str(existing["uuid"])
        )

    def set_status(self, row_id: int, status: str) -> int:
        """Move a signal to another lifecycle state (Phase 3 will use this).

        The analytical snapshot is deliberately *not* touched - only the status
        column is mutable, so outcome tracking can never rewrite history.
        """
        cursor = self.db.execute(
            "UPDATE signals SET status = ? WHERE id = ?", (status, int(row_id))
        )
        return int(cursor.rowcount or 0)

    # -- reads -------------------------------------------------------------
    def find(
        self,
        symbol: str,
        timeframe: str,
        strategy_name: str,
        candle_timestamp: Any,
    ) -> sqlite3.Row | None:
        return self.db.query_one(
            _SIGNAL_IDENTITY,
            (symbol, timeframe, strategy_name, _signal_time(candle_timestamp)),
        )

    def exists(
        self,
        symbol: str,
        timeframe: str,
        strategy_name: str,
        candle_timestamp: Any,
    ) -> bool:
        return self.find(symbol, timeframe, strategy_name, candle_timestamp) is not None

    def get_by_uuid(self, uuid: str) -> sqlite3.Row | None:
        """Find a signal by its unique UUID."""
        return self.db.query_one("SELECT * FROM signals WHERE uuid = ?", (str(uuid),))

    def latest_candle_timestamp(self, symbol: str, timeframe: str, strategy_name: str) -> Any:
        """Timestamp of the newest signal stored for a symbol/timeframe/strategy."""
        value = self.db.scalar(
            "SELECT MAX(candle_timestamp) FROM signals "
            "WHERE symbol = ? AND timeframe = ? AND strategy_name = ?",
            (symbol, timeframe, strategy_name),
        )
        return from_db(value)

    def recent(
        self, *, limit: int = 20, symbol: str | None = None, signal_type: str | None = None
    ) -> list[sqlite3.Row]:
        """Newest signals first, optionally filtered."""
        sql = "SELECT * FROM signals"
        clauses: list[str] = []
        params: list[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if signal_type:
            clauses.append("signal_type = ?")
            params.append(signal_type)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY candle_timestamp DESC, id DESC LIMIT ?"
        params.append(int(limit))
        return self.db.query(sql, tuple(params))

    def latest_for_symbol(
        self, symbol: str, timeframe: str, strategy_name: str
    ) -> sqlite3.Row | None:
        return self.db.query_one(
            "SELECT * FROM signals WHERE symbol = ? AND timeframe = ? AND strategy_name = ? "
            "ORDER BY candle_timestamp DESC, id DESC LIMIT 1",
            (symbol, timeframe, strategy_name),
        )

    def count(self, symbol: str | None = None) -> int:
        if symbol:
            return int(
                self.db.scalar("SELECT COUNT(*) FROM signals WHERE symbol = ?", (symbol,), default=0)
            )
        return int(self.db.scalar("SELECT COUNT(*) FROM signals", default=0))

    def type_counts(self) -> list[sqlite3.Row]:
        return self.db.query(
            "SELECT signal_type, COUNT(*) AS signals FROM signals GROUP BY signal_type ORDER BY signal_type"
        )

    def status_counts(self) -> list[sqlite3.Row]:
        return self.db.query(
            "SELECT status, COUNT(*) AS signals FROM signals GROUP BY status ORDER BY status"
        )

    def summaries(self) -> list[sqlite3.Row]:
        """Per symbol/timeframe/strategy totals, for the signal status report."""
        return self.db.query(
            """
            SELECT symbol, timeframe, strategy_name, COUNT(*) AS signals, MIN(candle_timestamp) AS first_candle,
                   MAX(candle_timestamp) AS last_candle
              FROM signals
             GROUP BY symbol, timeframe, strategy_name
             ORDER BY symbol, timeframe, strategy_name
            """
        )


# ---------------------------------------------------------------------------
# backtest_runs, backtest_trades, backtest_equity
# ---------------------------------------------------------------------------
_BACKTEST_RUN_COLUMNS = (
    "uuid",
    "symbol",
    "timeframe",
    "strategy_name",
    "strategy_version",
    "start_date",
    "end_date",
    "initial_balance",
    "lot_size",
    "commission_per_lot",
    "slippage_points",
    "spread_model",
    "swap_model",
    "config_hash",
    "dataset_hash",
    "dataset_candles",
    "decisions",
    "buy_signals",
    "sell_signals",
    "wait_signals",
    "trades_opened",
    "trades_closed",
    "trades_open_at_end",
    "skipped_signals",
    "net_profit",
    "profit_factor",
    "profit_factor_undefined",
    "expectancy",
    "expectancy_r",
    "win_rate",
    "max_drawdown",
    "max_drawdown_percentage",
    "longest_winning_streak",
    "longest_losing_streak",
    "unrealized_pnl",
    "final_balance",
    "peak_equity",
    "notes",
    "disclosures",
    "wait_reasons",
    "status",
    "error_message",
    "created_at",
    "completed_at",
    "replay_seconds",
)

_BACKTEST_TRADE_COLUMNS = (
    "uuid",
    "backtest_run_id",
    "symbol",
    "timeframe",
    "strategy_name",
    "strategy_version",
    "signal_timestamp",
    "entry_timestamp",
    "exit_timestamp",
    "direction",
    "reference_entry_price",
    "entry_price",
    "stop_loss",
    "take_profit",
    "exit_price",
    "lot_size",
    "risk_distance",
    "reward_distance",
    "risk_reward",
    "gross_pnl",
    "commission",
    "swap",
    "slippage_cost",
    "spread_cost",
    "net_pnl",
    "result",
    "state",
    "exit_reason",
    "r_multiple",
    "duration_seconds",
    "bars_held",
    "gapped",
    "signal_score",
    "context_json",
)

_BACKTEST_EQUITY_COLUMNS = (
    "backtest_run_id",
    "timestamp",
    "balance",
    "equity",
    "open_pnl",
    "drawdown",
    "drawdown_percentage",
)


class BacktestRepository:
    """Reads and writes the Phase-3 backtest tables."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save_run_result(self, result: Any) -> int:
        """Persist a complete BacktestRunResult including trades and equity curve."""
        m = result.metrics
        s = result.statistics
        created_at = getattr(result, "created_at", None) or utc_now()
        run_params = (
            str(result.run_uuid),
            str(result.symbol),
            str(result.timeframe),
            str(result.strategy_name),
            str(result.strategy_version),
            to_db(result.start),
            to_db(result.end),
            float(result.initial_balance),
            float(result.lot_size),
            float(result.commission_per_lot),
            float(result.slippage_points),
            str(result.spread_model),
            str(getattr(result, "swap_per_model", "none")),
            str(result.config_hash),
            str(result.dataset.hash if result.dataset else ""),
            int(result.dataset.candle_count if result.dataset else 0),
            int(s.decisions),
            int(s.buy_signals),
            int(s.sell_signals),
            int(s.wait_signals),
            int(s.trades_opened),
            int(s.trades_closed),
            int(s.trades_open_at_end),
            int(s.skipped_signals),
            float(m.net_profit) if m.net_profit is not None else None,
            float(m.profit_factor) if m.profit_factor is not None else None,
            1 if getattr(m, "profit_factor_undefined", False) else 0,
            float(m.expectancy) if m.expectancy is not None else None,
            float(m.expectancy_r) if m.expectancy_r is not None else None,
            float(m.win_rate) if m.win_rate is not None else None,
            float(m.maximum_drawdown) if m.maximum_drawdown is not None else None,
            float(m.maximum_drawdown_percentage) if m.maximum_drawdown_percentage is not None else None,
            int(m.longest_winning_streak),
            int(m.longest_losing_streak),
            float(m.unrealized_pnl),
            float(m.final_balance) if m.final_balance is not None else None,
            float(m.peak_equity) if m.peak_equity is not None else None,
            json.dumps(list(result.notes), default=str),
            json.dumps(list(result.disclosures), default=str),
            json.dumps(dict(result.wait_reasons), default=str),
            str(result.status),
            None,
            to_db(created_at),
            to_db(utc_now()),
            float(result.replay_seconds),
        )

        placeholders = ", ".join("?" for _ in _BACKTEST_RUN_COLUMNS)
        columns = ", ".join(_BACKTEST_RUN_COLUMNS)
        sql_run = f"INSERT INTO backtest_runs ({columns}) VALUES ({placeholders})"

        sql_trade = (
            f"INSERT INTO backtest_trades ({', '.join(_BACKTEST_TRADE_COLUMNS)}) "
            f"VALUES ({', '.join('?' for _ in _BACKTEST_TRADE_COLUMNS)})"
        )

        sql_equity = (
            f"INSERT INTO backtest_equity ({', '.join(_BACKTEST_EQUITY_COLUMNS)}) "
            f"VALUES ({', '.join('?' for _ in _BACKTEST_EQUITY_COLUMNS)})"
        )

        with self.db.transaction():
            cur = self.db.execute(sql_run, run_params)
            run_id = int(cur.lastrowid or 0)

            trade_rows = []
            for t in result.trades:
                trade_rows.append((
                    str(uuid4()),
                    run_id,
                    str(t.symbol),
                    str(t.timeframe),
                    str(t.strategy_name),
                    str(t.strategy_version),
                    to_db(t.signal_timestamp),
                    to_db(t.entry_timestamp),
                    to_db(t.exit_timestamp) if t.exit_timestamp else None,
                    str(t.direction),
                    float(t.reference_entry),
                    float(t.entry_price),
                    float(t.stop_loss),
                    float(t.take_profit),
                    float(t.exit_price) if t.exit_price is not None else None,
                    float(t.lot_size),
                    float(t.risk_distance),
                    float(t.reward_distance),
                    float(t.risk_reward) if t.risk_reward is not None else None,
                    float(t.gross_pnl),
                    float(t.commission),
                    float(t.swap),
                    float(t.slippage_cost),
                    float(t.spread_cost),
                    float(t.net_pnl),
                    str(t.result.value if hasattr(t.result, "value") else t.result),
                    str(t.state.value if hasattr(t.state, "value") else t.state),
                    str(t.exit_reason.value if hasattr(t.exit_reason, "value") else t.exit_reason) if t.exit_reason else None,
                    float(t.r_multiple),
                    float(t.duration_seconds),
                    int(t.bars_held),
                    1 if t.gapped else 0,
                    int(t.signal_score) if t.signal_score is not None else None,
                    json.dumps(dict(t.context_snapshot or {}), default=str),
                ))

            if trade_rows:
                self.db.executemany(sql_trade, trade_rows)

            equity_rows = []
            for pt in result.equity:
                equity_rows.append((
                    run_id,
                    to_db(pt.timestamp),
                    float(pt.balance),
                    float(pt.equity),
                    float(pt.open_pnl),
                    float(pt.drawdown),
                    float(pt.drawdown_percentage),
                ))

            if equity_rows:
                self.db.executemany(sql_equity, equity_rows)

        return run_id

    def set_status(
        self,
        run_id: int,
        status: str,
        *,
        error_message: str | None = None,
        completed_at: Any = None,
    ) -> int:
        """Update run status, error message, and completion timestamp."""
        sql = "UPDATE backtest_runs SET status = ?, error_message = ?, completed_at = ? WHERE id = ?"
        cur = self.db.execute(
            sql,
            (status, error_message, to_db(completed_at) if completed_at else to_db(utc_now()), int(run_id)),
        )
        return int(cur.rowcount or 0)

    def find_run(self, uuid: str) -> sqlite3.Row | None:
        """Find a backtest run by its UUID."""
        return self.db.query_one("SELECT * FROM backtest_runs WHERE uuid = ?", (str(uuid),))

    def find_run_by_id(self, run_id: int) -> sqlite3.Row | None:
        """Find a backtest run by its primary key ID."""
        return self.db.query_one("SELECT * FROM backtest_runs WHERE id = ?", (int(run_id),))

    def recent_runs(self, limit: int = 50, symbol: str | None = None) -> list[sqlite3.Row]:
        """Fetch newest backtest runs, optionally filtered by symbol."""
        if symbol:
            return self.db.query(
                "SELECT * FROM backtest_runs WHERE symbol = ? ORDER BY created_at DESC, id DESC LIMIT ?",
                (symbol, int(limit)),
            )
        return self.db.query(
            "SELECT * FROM backtest_runs ORDER BY created_at DESC, id DESC LIMIT ?",
            (int(limit),),
        )

    def run_trades(self, run_id: int, limit: int | None = None) -> list[sqlite3.Row]:
        """Fetch simulated trades for a backtest run in chronological order."""
        if limit:
            return self.db.query(
                "SELECT * FROM backtest_trades WHERE backtest_run_id = ? "
                "ORDER BY entry_timestamp ASC, id ASC LIMIT ?",
                (int(run_id), int(limit)),
            )
        return self.db.query(
            "SELECT * FROM backtest_trades WHERE backtest_run_id = ? "
            "ORDER BY entry_timestamp ASC, id ASC",
            (int(run_id),),
        )

    def run_equity(self, run_id: int) -> list[sqlite3.Row]:
        """Fetch equity curve points for a backtest run in chronological order."""
        return self.db.query(
            "SELECT * FROM backtest_equity WHERE backtest_run_id = ? ORDER BY timestamp ASC, id ASC",
            (int(run_id),),
        )

    def count(self, symbol: str | None = None) -> int:
        """Count total backtest runs, optionally filtered by symbol."""
        if symbol:
            return int(
                self.db.scalar(
                    "SELECT COUNT(*) FROM backtest_runs WHERE symbol = ?", (symbol,), default=0
                )
            )
        return int(self.db.scalar("SELECT COUNT(*) FROM backtest_runs", default=0))


# ---------------------------------------------------------------------------
# container
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Repositories:
    """Bundle of repositories sharing one :class:`Database`."""

    db: Database
    symbols: SymbolRepository
    candles: CandleRepository
    ticks: TickRepository
    sync_runs: SyncRunRepository
    signals: SignalRepository
    backtests: BacktestRepository
    learning: LearningRepository

    @classmethod
    def create(cls, db: Database) -> "Repositories":
        return cls(
            db=db,
            symbols=SymbolRepository(db),
            candles=CandleRepository(db),
            ticks=TickRepository(db),
            sync_runs=SyncRunRepository(db),
            signals=SignalRepository(db),
            backtests=BacktestRepository(db),
            learning=LearningRepository(db),
        )


__all__ = [
    "BacktestRepository",
    "CandleRepository",
    "CandleRow",
    "DEFAULT_CHUNK_SIZE",
    "LearningRepository",
    "Repositories",
    "STATUS_EMPTY",
    "STATUS_FAILED",
    "STATUS_PARTIAL",
    "STATUS_RUNNING",
    "STATUS_SUCCESS",
    "SignalRepository",
    "SignalSaveResult",
    "SymbolRepository",
    "SyncRunRepository",
    "TickRepository",
]
