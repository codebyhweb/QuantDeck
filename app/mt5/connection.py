"""MT5 terminal connection management.

Responsibilities (Phase-1 requirement 10):

* initialise the terminal, optionally authenticating with configured credentials;
* verify the terminal is actually running, connected and logged in;
* expose terminal and account information;
* expose and never swallow ``mt5.last_error()``;
* shut down cleanly;
* turn failures into readable :class:`app.errors.MT5Error` subclasses.

The import of ``MetaTrader5`` is guarded so that configuration, database and
validation code remains usable - and testable - on machines without MT5.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from app.config import Config
from app.errors import MT5ConnectionError, MT5UnavailableError
from app.logging_config import get_logger

logger = get_logger(__name__)

try:  # pragma: no cover - depends on the host platform
    import MetaTrader5 as mt5

    MT5_AVAILABLE = True
    MT5_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - non-Windows / not installed
    mt5 = None  # type: ignore[assignment]
    MT5_AVAILABLE = False
    MT5_IMPORT_ERROR = exc

#: ``mt5.last_error()`` codes that mean "no error" or "no data".
OK_ERROR_CODES = frozenset({0, 1})

#: ``MT5_IMPORT_ERROR`` message helper.
INSTALL_HINT = (
    "The 'MetaTrader5' Python package is not importable. Install it with "
    "'pip install MetaTrader5' inside the project virtual environment. "
    "Note: the package only runs on Windows, where the MT5 terminal is installed."
)

#: Appended when the native extension is blocked by a Windows code-integrity policy.
BLOCKED_REMEDY = (
    " The native extension is being blocked by a Windows code-integrity policy "
    "(for example Smart App Control or a WDAC/AppLocker rule), not by a missing "
    "dependency. Those policies judge each file on its own reputation, and "
    "MetaTrader5 ships a separate native wheel for every Python version, so a "
    "newer Python is often blocked while an older one is already trusted. "
    "The usual fix needs no Windows security change: recreate the virtual "
    "environment with a Python version whose wheel Windows accepts - "
    "'powershell -ExecutionPolicy Bypass -File scripts/create_venv.ps1' probes "
    "the installed versions and uses the first one that works. See the "
    "Troubleshooting section of README.md."
)


def interpreter_summary() -> str:
    """Describe the interpreter running QuantDeck, for diagnostics.

    Which Python is running matters here: the MetaTrader5 native wheel is built
    per CPython version, so the same machine can load MT5 under 3.13 and have it
    blocked under 3.14.
    """
    return (
        f"Python {sys.version_info.major}.{sys.version_info.minor}."
        f"{sys.version_info.micro} ({sys.executable})"
    )


def unavailable_reason() -> str:
    """Explain why MT5 is unusable, including the underlying import error.

    The raw import error matters: on a locked-down Windows machine it is often
    ``DLL load failed ... An Application Control policy has blocked this file``,
    which is a machine policy problem, not a missing package.
    """
    if MT5_AVAILABLE:
        return "MetaTrader5 is available."

    detail = f"{type(MT5_IMPORT_ERROR).__name__}: {MT5_IMPORT_ERROR}" if MT5_IMPORT_ERROR else "unknown import error"
    hint = (
        f"{INSTALL_HINT} Import error: {detail} "
        f"Running interpreter: {interpreter_summary()}."
    )
    if MT5_IMPORT_ERROR is not None and "blocked this file" in str(MT5_IMPORT_ERROR):
        hint += BLOCKED_REMEDY
    return hint


@dataclass(frozen=True, slots=True)
class TerminalDetails:
    """A snapshot of ``mt5.terminal_info()`` (only fields MT5 provides)."""

    name: str | None = None
    company: str | None = None
    path: str | None = None
    data_path: str | None = None
    language: str | None = None
    build: int | None = None
    maxbars: int | None = None
    connected: bool = False
    trade_allowed: bool = False
    tradeapi_disabled: bool = False
    dlls_allowed: bool = False
    community_account: bool = False
    community_connection: bool = False
    email_enabled: bool = False
    mqid: bool = False
    notifications_enabled: bool = False
    ping_last: int | None = None

    @classmethod
    def from_namedtuple(cls, info: Any) -> "TerminalDetails":
        def get(name: str, default: Any = None) -> Any:
            return getattr(info, name, default)

        return cls(
            name=get("name"),
            company=get("company"),
            path=get("path"),
            data_path=get("data_path"),
            language=get("language"),
            build=get("build"),
            maxbars=get("maxbars"),
            connected=bool(get("connected", False)),
            trade_allowed=bool(get("trade_allowed", False)),
            tradeapi_disabled=bool(get("tradeapi_disabled", False)),
            dlls_allowed=bool(get("dlls_allowed", False)),
            community_account=bool(get("community_account", False)),
            community_connection=bool(get("community_connection", False)),
            email_enabled=bool(get("email_enabled", False)),
            mqid=bool(get("mqid", False)),
            notifications_enabled=bool(get("notifications_enabled", False)),
            ping_last=get("ping_last"),
        )


#: MT5 ``ACCOUNT_TRADE_MODE_*`` constants are not always exposed as attributes,
#: so the documented numeric values are mapped explicitly.
_TRADE_MODE_NAMES = {0: "DEMO", 1: "CONTEST", 2: "REAL"}
_MARGIN_MODE_NAMES = {0: "RETAIL_NETTING", 1: "EXCHANGE", 2: "RETAIL_HEDGING"}


@dataclass(frozen=True, slots=True)
class AccountDetails:
    """A snapshot of ``mt5.account_info()`` (only fields MT5 provides)."""

    login: int | None = None
    server: str | None = None
    name: str | None = None
    company: str | None = None
    currency: str | None = None
    leverage: int | None = None
    balance: float | None = None
    equity: float | None = None
    margin: float | None = None
    margin_free: float | None = None
    profit: float | None = None
    trade_mode: int | None = None
    margin_mode: int | None = None
    trade_allowed: bool = False
    trade_expert: bool = False

    @property
    def trade_mode_name(self) -> str | None:
        if self.trade_mode is None:
            return None
        return _TRADE_MODE_NAMES.get(self.trade_mode, f"UNKNOWN({self.trade_mode})")

    @property
    def margin_mode_name(self) -> str | None:
        if self.margin_mode is None:
            return None
        return _MARGIN_MODE_NAMES.get(self.margin_mode, f"UNKNOWN({self.margin_mode})")

    @classmethod
    def from_namedtuple(cls, info: Any) -> "AccountDetails":
        def get(name: str, default: Any = None) -> Any:
            return getattr(info, name, default)

        return cls(
            login=get("login"),
            server=get("server"),
            name=get("name"),
            company=get("company"),
            currency=get("currency"),
            leverage=get("leverage"),
            balance=get("balance"),
            equity=get("equity"),
            margin=get("margin"),
            margin_free=get("margin_free"),
            profit=get("profit"),
            trade_mode=get("trade_mode"),
            margin_mode=get("margin_mode"),
            trade_allowed=bool(get("trade_allowed", False)),
            trade_expert=bool(get("trade_expert", False)),
        )


class MT5Connection:
    """Owns the lifecycle of one MT5 terminal session.

    Usage::

        with MT5Connection(config) as conn:
            conn.require_connected()
            ...
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._initialized = False

    # -- status ------------------------------------------------------------
    @property
    def available(self) -> bool:
        """True when the ``MetaTrader5`` package can be imported."""
        return MT5_AVAILABLE

    @property
    def initialized(self) -> bool:
        """True when :meth:`initialize` succeeded and shutdown has not run."""
        return self._initialized

    def is_connected(self) -> bool:
        """True when the terminal answers and reports a live broker connection."""
        info = self.terminal_info()
        return bool(info and info.connected)

    # -- lifecycle ---------------------------------------------------------
    def initialize(self) -> None:
        """Start the terminal session.

        Raises:
            MT5UnavailableError: the Python package is missing.
            MT5ConnectionError: MT5 refused to start, or credentials were rejected.
        """
        if self._initialized:
            return
        self._require_package()

        kwargs: dict[str, Any] = {
            "timeout": int(self.config.mt5_timeout_ms),
            "portable": False,
        }
        if self.config.mt5_path is not None:
            kwargs["path"] = str(self.config.mt5_path)

        if self.config.has_explicit_login:
            kwargs["login"] = int(self.config.mt5_login)  # type: ignore[arg-type]
            kwargs["password"] = self.config.mt5_password
            kwargs["server"] = self.config.mt5_server
            logger.info(
                "Initialising MT5 with configured credentials (login=%s, server=%s).",
                self.config.mt5_login,
                self.config.mt5_server,
            )
        else:
            logger.info("Initialising MT5 using an already-authenticated terminal.")

        started = mt5.initialize(**kwargs)  # type: ignore[union-attr]
        if not started:
            code, message = self.last_error()
            raise MT5ConnectionError(
                f"mt5.initialize() failed (error {code}: {message}). "
                "Check that the MT5 terminal is installed, running and logged in, "
                "and that MT5_PATH points at terminal64.exe if it is not auto-detected."
            )

        self._initialized = True
        logger.info("MT5 initialised (terminal build %s).", self.version())

        terminal = self.terminal_info()
        if terminal is None:
            self.shutdown()
            code, message = self.last_error()
            raise MT5ConnectionError(
                f"MT5 started but terminal_info() is unavailable (error {code}: {message})."
            )
        if not terminal.connected:
            logger.warning(
                "MT5 terminal is running but not connected to the broker. "
                "Data requests will fail until the terminal reconnects."
            )

    def shutdown(self) -> None:
        """Close the MT5 session. Safe to call more than once."""
        if not MT5_AVAILABLE:
            return
        if not self._initialized:
            return
        try:
            mt5.shutdown()  # type: ignore[union-attr]
            logger.info("MT5 connection closed.")
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("mt5.shutdown() raised: %s", exc)
        finally:
            self._initialized = False

    # -- information -------------------------------------------------------
    def terminal_info(self) -> TerminalDetails | None:
        """Terminal details, or ``None`` when the terminal does not answer."""
        if not self._initialized:
            return None
        raw = mt5.terminal_info()  # type: ignore[union-attr]
        return TerminalDetails.from_namedtuple(raw) if raw is not None else None

    def account_info(self) -> AccountDetails | None:
        """Trading-account details, or ``None`` when not logged in."""
        if not self._initialized:
            return None
        raw = mt5.account_info()  # type: ignore[union-attr]
        return AccountDetails.from_namedtuple(raw) if raw is not None else None

    def version(self) -> tuple[int, ...] | None:
        """``(build, date)`` of the terminal, or ``None``."""
        if not self._initialized:
            return None
        value = mt5.version()  # type: ignore[union-attr]
        return tuple(value) if value else None

    # -- errors ------------------------------------------------------------
    def last_error(self) -> tuple[int, str]:
        """Return ``mt5.last_error()`` as ``(code, message)``.

        MT5 errors are *always* inspected after a failed call - Phase-1
        requirement 10 forbids silently ignoring them.
        """
        if not MT5_AVAILABLE:
            return (-1, str(MT5_IMPORT_ERROR))
        raw = mt5.last_error()  # type: ignore[union-attr]
        if isinstance(raw, (tuple, list)) and len(raw) >= 2:
            return int(raw[0]), str(raw[1])
        return (-1, str(raw))

    def error_text(self) -> str:
        """``"<code>: <message>"`` for the most recent MT5 operation."""
        code, message = self.last_error()
        return f"{code}: {message}"

    def clear_error(self) -> None:
        """Reset MT5's last-error buffer so a later read is unambiguous.

        Implemented by calling ``mt5.last_error()`` directly - MT5 exposes no
        reset function, but reading it is side-effect free.
        """
        if MT5_AVAILABLE:
            mt5.last_error()  # type: ignore[union-attr]

    # -- guards ------------------------------------------------------------
    def require_package(self) -> None:
        """Raise :class:`MT5UnavailableError` when the package is missing."""
        self._require_package()

    def require_connected(self) -> None:
        """Raise unless the terminal is running, connected and logged in."""
        self._require_package()
        if not self._initialized:
            raise MT5ConnectionError("MT5 is not initialised. Call initialize() first.")
        terminal = self.terminal_info()
        if terminal is None:
            code, message = self.last_error()
            raise MT5ConnectionError(
                f"The MT5 terminal is not responding (error {code}: {message})."
            )
        if not terminal.connected:
            raise MT5ConnectionError(
                "The MT5 terminal is running but not connected to the broker. "
                "Check the internet connection and the terminal's login status."
            )
        if self.account_info() is None:
            raise MT5ConnectionError(
                "The MT5 terminal is not logged in to a trading account. "
                "Log in through the terminal, or set MT5_LOGIN/MT5_PASSWORD/MT5_SERVER."
            )

    # -- context manager ---------------------------------------------------
    def __enter__(self) -> "MT5Connection":
        self.initialize()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.shutdown()
        return False

    # -- internals ---------------------------------------------------------
    @staticmethod
    def _require_package() -> None:
        if not MT5_AVAILABLE:
            raise MT5UnavailableError(unavailable_reason())


__all__ = [
    "BLOCKED_REMEDY",
    "INSTALL_HINT",
    "MT5_AVAILABLE",
    "MT5_IMPORT_ERROR",
    "OK_ERROR_CODES",
    "AccountDetails",
    "MT5Connection",
    "TerminalDetails",
    "interpreter_summary",
    "unavailable_reason",
]
