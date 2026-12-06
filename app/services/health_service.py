"""Connection and storage health check (Phase-1 requirement 11).

Every value in a health report comes from the live terminal or from SQLite. When
something is unavailable the report says so and carries the real MT5/SQLite
error text - nothing is shown as "OK" without having been checked.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from app.config import Config
from app.database.connection import Database
from app.database.repositories import Repositories
from app.database.schema import SCHEMA_VERSION, create_schema, get_schema_version
from app.errors import DatabaseError, QuantDeckError
from app.logging_config import get_logger
from app.mt5.connection import (
    AccountDetails,
    MT5Connection,
    TerminalDetails,
    unavailable_reason,
)
from app.mt5.symbols import SymbolService
from app.timeutils import utc_now

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class HealthReport:
    """Structured health snapshot; the CLI renders it."""

    app_name: str
    checked_at: datetime

    # MT5
    mt5_available: bool = False
    mt5_initialized: bool = False
    mt5_connected: bool = False
    mt5_logged_in: bool = False
    terminal: TerminalDetails | None = None
    account: AccountDetails | None = None
    mt5_error: str | None = None

    # Symbols
    symbols_available: int | None = None
    configured_symbols: tuple[str, ...] = ()
    missing_symbols: tuple[str, ...] = ()

    # Database
    database_ok: bool = False
    database_path: str = ""
    database_error: str | None = None
    schema_version: int | None = None
    integrity: str | None = None
    stored_symbols: int = 0
    candle_rows: int = 0
    tick_rows: int = 0
    sync_runs: int = 0

    @property
    def healthy(self) -> bool:
        """Healthy means: MT5 usable *and* the database usable."""
        return self.mt5_ok and self.database_ok

    @property
    def mt5_ok(self) -> bool:
        return self.mt5_available and self.mt5_initialized and self.mt5_connected and self.mt5_logged_in

    @property
    def status(self) -> str:
        return "HEALTHY" if self.healthy else "UNHEALTHY"

    def exit_code(self) -> int:
        from app.errors import MT5Error

        if self.healthy:
            return 0
        if not self.database_ok:
            return DatabaseError.exit_code
        return MT5Error.exit_code


class HealthService:
    """Builds a :class:`HealthReport` from the real MT5 terminal and SQLite."""

    def __init__(self, config: Config, connection: MT5Connection, db: Database) -> None:
        self.config = config
        self.connection = connection
        self.db = db

    def check(self) -> HealthReport:
        """Run the full check. Never raises for an unavailable component."""
        checked_at = utc_now()
        logger.info("Health check started.")

        mt5_fields = self._check_mt5()
        db_fields = self._check_database()

        report = HealthReport(
            app_name=self.config.app_name,
            checked_at=checked_at,
            configured_symbols=self.config.symbols,
            **mt5_fields,
            **db_fields,
        )

        logger.info(
            "Health check finished: %s (MT5=%s, database=%s).",
            report.status,
            "OK" if report.mt5_ok else "FAILED",
            "OK" if report.database_ok else "FAILED",
        )
        return report

    # -- MT5 ---------------------------------------------------------------
    def _check_mt5(self) -> dict:
        fields: dict = {
            "mt5_available": self.connection.available,
            "mt5_initialized": False,
            "mt5_connected": False,
            "mt5_logged_in": False,
            "terminal": None,
            "account": None,
            "mt5_error": None,
            "symbols_available": None,
            "missing_symbols": (),
        }

        if not self.connection.available:
            reason = unavailable_reason()
            fields["mt5_error"] = reason
            logger.error("MetaTrader5 package unavailable: %s", reason)
            return fields

        try:
            self.connection.initialize()
        except QuantDeckError as exc:
            fields["mt5_error"] = str(exc)
            logger.error("MT5 initialisation failed: %s", exc)
            return fields
        except Exception as exc:  # pragma: no cover - unexpected MT5 failure
            fields["mt5_error"] = f"Unexpected MT5 failure: {type(exc).__name__}: {exc}"
            logger.exception("Unexpected failure during MT5 initialisation.")
            return fields

        fields["mt5_initialized"] = True

        terminal = self.connection.terminal_info()
        account = self.connection.account_info()
        fields["terminal"] = terminal
        fields["account"] = account
        fields["mt5_connected"] = bool(terminal and terminal.connected)
        fields["mt5_logged_in"] = account is not None

        problems: list[str] = []
        if terminal is None:
            problems.append(
                f"terminal_info() returned nothing (MT5 error {self.connection.error_text()})"
            )
        elif not terminal.connected:
            problems.append("the terminal is running but not connected to the broker")
        if account is None:
            problems.append(
                "the terminal is not logged in to a trading account "
                f"(MT5 error {self.connection.error_text()})"
            )
        if problems:
            fields["mt5_error"] = "; ".join(problems) + "."

        # Symbol visibility is only checkable once the terminal is usable.
        if fields["mt5_connected"] and fields["mt5_logged_in"]:
            try:
                service = SymbolService(self.connection)
                names = set(service.available_names())
                fields["symbols_available"] = len(names)
                fields["missing_symbols"] = tuple(
                    symbol for symbol in self.config.symbols if symbol not in names
                )
                if fields["missing_symbols"]:
                    logger.warning(
                        "Configured symbol(s) not offered by this broker: %s",
                        ", ".join(fields["missing_symbols"]),
                    )
            except QuantDeckError as exc:
                logger.warning("Could not enumerate broker symbols: %s", exc)

        return fields

    # -- database ----------------------------------------------------------
    def _check_database(self) -> dict:
        fields: dict = {
            "database_ok": False,
            "database_path": str(self.config.database_path),
            "database_error": None,
            "schema_version": None,
            "integrity": None,
            "stored_symbols": 0,
            "candle_rows": 0,
            "tick_rows": 0,
            "sync_runs": 0,
        }
        try:
            self.db.connect()
            create_schema(self.db)
            repositories = Repositories.create(self.db)
            fields["schema_version"] = get_schema_version(self.db) or SCHEMA_VERSION
            fields["integrity"] = self.db.integrity_check()
            fields["stored_symbols"] = repositories.symbols.count()
            fields["candle_rows"] = repositories.candles.count()
            fields["tick_rows"] = repositories.ticks.count()
            fields["sync_runs"] = repositories.sync_runs.count()
            fields["database_ok"] = fields["integrity"] == "ok"
            if not fields["database_ok"]:
                fields["database_error"] = f"integrity_check returned {fields['integrity']!r}"
        except QuantDeckError as exc:
            fields["database_error"] = str(exc)
            logger.error("Database health check failed: %s", exc)
        except Exception as exc:  # pragma: no cover - unexpected SQLite failure
            fields["database_error"] = f"Unexpected database failure: {type(exc).__name__}: {exc}"
            logger.exception("Unexpected failure during the database health check.")
        return fields


__all__ = ["HealthReport", "HealthService"]
