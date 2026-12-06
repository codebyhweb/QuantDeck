"""SQLite connection wrapper.

Design decisions:

* **Autocommit mode** (``isolation_level=None``) with explicit ``BEGIN``/
  ``COMMIT`` inside :meth:`Database.transaction`. Python's implicit transaction
  handling has changed between releases; being explicit keeps commits
  predictable and makes nested ``transaction()`` calls safe no-ops.
* **WAL journal** for a single local writer; it keeps reads fast while a long
  history sync is writing.
* **``sqlite3.Row``** rows, so callers use ``row["column"]``.
* Every ``sqlite3.Error`` is re-raised as :class:`app.errors.DatabaseError` so
  the CLI has one error vocabulary to handle.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from app.errors import DatabaseError
from app.logging_config import get_logger

logger = get_logger(__name__)

MEMORY_DSN = ":memory:"


@dataclass(frozen=True, slots=True)
class InsertCounts:
    """Row-level outcome of a batch write.

    ``discarded`` counts rows the database itself refused (a CHECK or NOT NULL
    violation). Python-side validation should prevent that entirely, so a
    non-zero value means a validation bug worth investigating - it is reported
    rather than raised so that one bad row cannot abort a long sync.
    """

    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    discarded: int = 0

    @property
    def total(self) -> int:
        return self.inserted + self.updated + self.unchanged + self.discarded

    def __add__(self, other: "InsertCounts") -> "InsertCounts":
        return InsertCounts(
            inserted=self.inserted + other.inserted,
            updated=self.updated + other.updated,
            unchanged=self.unchanged + other.unchanged,
            discarded=self.discarded + other.discarded,
        )


class Database:
    """Owns a single SQLite connection."""

    def __init__(
        self,
        path: str | Path,
        *,
        busy_timeout_ms: int = 10_000,
        check_same_thread: bool = False,
    ) -> None:
        text = str(path)
        if text == MEMORY_DSN:
            self.path: Path | None = None
            self._dsn = MEMORY_DSN
        else:
            self.path = Path(path)
            self._dsn = str(self.path)
        self.busy_timeout_ms = int(busy_timeout_ms)
        self.check_same_thread = bool(check_same_thread)
        self._connection: sqlite3.Connection | None = None
        self._depth = 0

    # -- lifecycle ---------------------------------------------------------
    @property
    def connected(self) -> bool:
        return self._connection is not None

    @property
    def connection(self) -> sqlite3.Connection:
        """The live connection, opening it on first use."""
        return self._require_connection()

    def connect(self) -> "Database":
        """Open (or re-open) the database, creating the file and its folder."""
        if self._connection is not None:
            return self

        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise DatabaseError(
                    f"Could not create the database directory {self.path.parent}: {exc}"
                ) from exc

        try:
            connection = sqlite3.connect(
                self._dsn,
                timeout=self.busy_timeout_ms / 1000.0,
                isolation_level=None,  # explicit transactions only
                check_same_thread=self.check_same_thread,
            )
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not open the SQLite database {self._dsn}: {exc}") from exc

        connection.row_factory = sqlite3.Row
        self._connection = connection
        self._apply_pragmas()
        logger.debug("SQLite connection opened: %s", self._dsn)
        return self

    def close(self) -> None:
        """Close the connection. Safe to call repeatedly."""
        if self._connection is None:
            return
        try:
            self._connection.close()
        except sqlite3.Error as exc:  # pragma: no cover - defensive
            logger.warning("Error while closing the database: %s", exc)
        finally:
            self._connection = None
            self._depth = 0
            logger.debug("SQLite connection closed.")

    # -- pragmas -----------------------------------------------------------
    def _apply_pragmas(self) -> None:
        connection = self._require_connection()
        statements = ["PRAGMA foreign_keys = ON", f"PRAGMA busy_timeout = {self.busy_timeout_ms}"]
        if self.path is not None:
            # WAL is a file-database feature; :memory: ignores it harmlessly but
            # skipping it avoids a needless statement.
            statements.insert(0, "PRAGMA journal_mode = WAL")
            statements.append("PRAGMA synchronous = NORMAL")
        for statement in statements:
            try:
                connection.execute(statement)
            except sqlite3.Error as exc:  # pragma: no cover - environment specific
                logger.debug("PRAGMA failed (%s): %s", statement, exc)

    # -- statements --------------------------------------------------------
    def execute(self, sql: str, params: Sequence[Any] | Mapping[str, Any] = ()) -> sqlite3.Cursor:
        """Run a single statement."""
        connection = self._require_connection()
        try:
            return connection.execute(sql, params)
        except sqlite3.Error as exc:
            raise DatabaseError(f"SQL error: {exc} (statement: {_shorten(sql)})") from exc

    def executemany(
        self, sql: str, seq: Sequence[Sequence[Any] | Mapping[str, Any]]
    ) -> sqlite3.Cursor:
        """Run one statement against many parameter sets."""
        connection = self._require_connection()
        try:
            return connection.executemany(sql, seq)
        except sqlite3.Error as exc:
            raise DatabaseError(f"SQL error: {exc} (statement: {_shorten(sql)})") from exc

    def query(
        self, sql: str, params: Sequence[Any] | Mapping[str, Any] = ()
    ) -> list[sqlite3.Row]:
        """Run a SELECT and return all rows."""
        return list(self.execute(sql, params).fetchall())

    def query_one(
        self, sql: str, params: Sequence[Any] | Mapping[str, Any] = ()
    ) -> sqlite3.Row | None:
        """Run a SELECT and return the first row, or ``None``."""
        return self.execute(sql, params).fetchone()

    def scalar(
        self, sql: str, params: Sequence[Any] | Mapping[str, Any] = (), default: Any = None
    ) -> Any:
        """Return the first column of the first row, or *default*."""
        row = self.query_one(sql, params)
        if row is None:
            return default
        value = row[0]
        return default if value is None else value

    # -- transactions ------------------------------------------------------
    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Explicit transaction; nested calls join the outer transaction.

        A batch of candle inserts must be all-or-nothing: a crash halfway
        through a 30 000-row sync must not leave the database claiming data it
        does not have.
        """
        connection = self._require_connection()
        outermost = self._depth == 0
        if outermost:
            try:
                connection.execute("BEGIN")
            except sqlite3.Error as exc:
                raise DatabaseError(f"Could not begin a transaction: {exc}") from exc
        self._depth += 1
        try:
            yield connection
        except BaseException:
            self._depth -= 1
            if outermost:
                try:
                    connection.execute("ROLLBACK")
                except sqlite3.Error as exc:  # pragma: no cover - defensive
                    logger.error("Rollback failed: %s", exc)
            raise
        else:
            self._depth -= 1
            if outermost:
                try:
                    connection.execute("COMMIT")
                except sqlite3.Error as exc:
                    raise DatabaseError(f"Could not commit the transaction: {exc}") from exc

    # -- helpers -----------------------------------------------------------
    def table_names(self) -> list[str]:
        """Names of the tables that currently exist."""
        rows = self.query(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        return [row["name"] for row in rows]

    def integrity_check(self) -> str:
        """``PRAGMA integrity_check`` result - ``"ok"`` when healthy."""
        return str(self.scalar("PRAGMA integrity_check", default="unknown"))

    @property
    def total_changes(self) -> int:
        """Rows inserted/updated/deleted on this connection since it opened.

        Used to derive *actual* write counts: ``INSERT OR IGNORE`` silently
        skips rows the database refuses, so the number of parameters handed to
        ``executemany`` is not the number of rows stored.
        """
        return int(self._require_connection().total_changes)

    def file_size_bytes(self) -> int | None:
        """Size of the database file, or ``None`` for an in-memory database."""
        if self.path is None or not self.path.exists():
            return None
        return self.path.stat().st_size

    # -- context manager ---------------------------------------------------
    def __enter__(self) -> "Database":
        return self.connect()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    # -- internals ---------------------------------------------------------
    def _require_connection(self) -> sqlite3.Connection:
        if self._connection is None:
            self.connect()
        assert self._connection is not None  # connect() either connects or raises
        return self._connection


def _shorten(sql: str, limit: int = 120) -> str:
    collapsed = " ".join(sql.split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 3] + "..."


__all__ = ["Database", "InsertCounts", "MEMORY_DSN"]
