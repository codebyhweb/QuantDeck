"""Configuration loading and validation.

All operator-tunable behaviour lives in ``.env`` (see ``.env.example``). Nothing
about the broker, account, credentials or paths is hardcoded.

Credentials are optional: an already-authenticated MT5 terminal needs none.
When credentials *are* supplied they are only ever handed to
``mt5.initialize()`` and are never logged (see ``app.logging_config``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from dotenv import load_dotenv

from app.errors import ConfigError
from app.learning.settings import LEARNING_ENV_KEYS, LearningSettings
from app.signals.settings import SIGNAL_ENV_KEYS, StrategySettings
from app.timeframes import TIMEFRAMES, is_valid_timeframe, normalize_timeframe

#: Repository root - the directory that holds ``main.py``.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Default location of the dotenv file.
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

VALID_LOG_LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

#: Characters that legitimately appear in broker symbol names. Broken Tick /
#: Gold / CFD symbols can look like ``EURUSD.a``, ``XAUUSD#``, ``USDJPY_ecn``...
_SYMBOL_ALLOWED_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-#+!$&^"
)

#: Largest plausible broker clock offset (UTC-14:00 .. UTC+14:00), in minutes.
MAX_SERVER_UTC_OFFSET_MINUTES = 14 * 60


# ---------------------------------------------------------------------------
# Small parsing helpers - each one raises ConfigError with an actionable text
# ---------------------------------------------------------------------------
def _clean(value: Any) -> str | None:
    """Normalise a raw env value; empty/whitespace-only becomes ``None``."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_int(key: str, raw: Any, *, default: int | None = None) -> int | None:
    text = _clean(raw)
    if text is None:
        return default
    try:
        return int(text)
    except (TypeError, ValueError):
        raise ConfigError(
            f"{key} must be a whole number, got {text!r}"
        ) from None


def _parse_str(key: str, raw: Any, *, default: str | None = None) -> str | None:
    text = _clean(raw)
    return default if text is None else text


def parse_symbols(raw: Any, *, key: str = "SYMBOLS") -> tuple[str, ...]:
    """Parse a comma-separated symbol list into an ordered, de-duplicated tuple.

    Whitespace around entries is ignored and duplicates are dropped (order
    preserved). Anything else - an empty list, or an entry containing
    characters that cannot appear in a broker symbol - is a hard error, because
    a typo here would silently change which instrument QuantDeck records.

    Raises:
        ConfigError: if the list is empty or contains invalid entries.
    """
    text = _clean(raw)
    if text is None:
        raise ConfigError(f"{key} is empty. Provide at least one symbol, e.g. {key}=EURUSD,GBPUSD")

    items: list[str] = []
    for chunk in text.split(","):
        candidate = chunk.strip().upper()
        if not candidate:
            # "...EURUSD,,GBPUSD" - tolerate a stray separator.
            continue
        invalid = sorted(set(candidate) - _SYMBOL_ALLOWED_CHARS)
        if invalid or not candidate[0].isalpha():
            raise ConfigError(
                f"{key} contains an invalid symbol {candidate!r}"
                + (f" (unexpected characters: {''.join(invalid)})" if invalid else "")
                + ". Expected something like EURUSD, EURUSD.a or XAUUSD."
            )
        if candidate not in items:
            items.append(candidate)

    if not items:
        raise ConfigError(f"{key} contains no usable symbols.")
    return tuple(items)


def parse_timeframes(
    raw: Any, *, key: str = "SYNC_TIMEFRAMES", fallback: str | None = None
) -> tuple[str, ...]:
    """Parse a comma-separated timeframe list.

    Falls back to *fallback* when the value is absent, and to
    :data:`app.timeframes.TIMEFRAMES` mapping rules for validation.

    Raises:
        ConfigError: if a timeframe name is unsupported.
    """
    text = _clean(raw) or _clean(fallback)
    if text is None:
        raise ConfigError(f"{key} is empty and no default timeframe is configured.")

    items: list[str] = []
    for chunk in text.split(","):
        candidate = normalize_timeframe(chunk)
        if not candidate:
            continue
        if not is_valid_timeframe(candidate):
            raise ConfigError(
                f"{key} contains an unsupported timeframe {candidate!r}. "
                f"Supported: {', '.join(TIMEFRAMES)}"
            )
        if candidate not in items:
            items.append(candidate)

    if not items:
        raise ConfigError(f"{key} contains no usable timeframes.")
    return tuple(items)


def parse_timeframe(raw: Any, *, key: str = "DEFAULT_TIMEFRAME") -> str:
    """Parse and validate a single timeframe name."""
    text = _clean(raw)
    if text is None:
        raise ConfigError(f"{key} is empty.")
    candidate = normalize_timeframe(text)
    if not is_valid_timeframe(candidate):
        raise ConfigError(
            f"{key} value {text!r} is not a supported timeframe. "
            f"Supported: {', '.join(TIMEFRAMES)}"
        )
    return candidate


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Config:
    """Immutable, validated QuantDeck configuration."""

    app_name: str = "QuantDeck"

    # --- MetaTrader 5 ------------------------------------------------------
    mt5_path: Path | None = None
    mt5_login: int | None = None
    mt5_password: str | None = None
    mt5_server: str | None = None
    mt5_timeout_ms: int = 60_000
    #: Lead of the MT5 terminal clock over UTC, in minutes. ``None`` means
    #: "measure it"; MT5 epoch fields carry the broker's server clock, not UTC.
    mt5_server_utc_offset: int | None = None

    # --- Storage -----------------------------------------------------------
    database_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "quantdeck.db")
    log_path: Path = field(default_factory=lambda: PROJECT_ROOT / "logs" / "quantdeck.log")

    # --- Data collection ---------------------------------------------------
    default_timeframe: str = "M15"
    sync_timeframes: tuple[str, ...] = ("M15", "H1", "H4")
    history_days: int = 365
    #: Empty by default: which instruments to record must be configured
    #: explicitly. ``Config.from_mapping`` refuses to build a config without it.
    symbols: tuple[str, ...] = ()
    mt5_max_bars_per_request: int = 50_000

    # --- Signal engine (Phase 2) ------------------------------------------
    #: Indicator periods, score weights and thresholds. Built from the same
    #: mapping as everything else, so there is exactly one configuration source.
    signal: StrategySettings = field(default_factory=StrategySettings)

    # --- Adaptive learning (Phase 4) --------------------------------------
    learning: LearningSettings = field(default_factory=LearningSettings)

    # --- Diagnostics -------------------------------------------------------
    log_level: str = "INFO"

    # --- Provenance (not from .env) ----------------------------------------
    base_dir: Path = PROJECT_ROOT
    env_file: Path | None = None
    env_file_loaded: bool = False

    # -- derived ------------------------------------------------------------
    @property
    def has_explicit_login(self) -> bool:
        """True when full MT5 credentials were configured."""
        return bool(self.mt5_login and self.mt5_password and self.mt5_server)

    @property
    def log_level_name(self) -> str:
        return self.log_level.upper()

    def secrets(self) -> tuple[str, ...]:
        """Values that must never appear in log output."""
        return tuple(v for v in (self.mt5_password,) if v)

    def safe_summary(self) -> dict[str, Any]:
        """Configuration summary safe for logging (passwords never included)."""
        return {
            "app_name": self.app_name,
            "mt5_path": str(self.mt5_path) if self.mt5_path else "(auto-discover)",
            "mt5_login": "set" if self.mt5_login else "(not set)",
            "mt5_password": "set" if self.mt5_password else "(not set)",
            "mt5_server": self.mt5_server or "(not set)",
            "mt5_server_utc_offset": (
                f"{self.mt5_server_utc_offset} min (configured)"
                if self.mt5_server_utc_offset is not None
                else "(auto-detect)"
            ),
            "database_path": str(self.database_path),
            "log_path": str(self.log_path),
            "default_timeframe": self.default_timeframe,
            "sync_timeframes": ",".join(self.sync_timeframes),
            "history_days": self.history_days,
            "symbols": ",".join(self.symbols),
            "log_level": self.log_level_name,
            "signal": self.signal.safe_summary(),
            "learning": {
                "enabled": self.learning.enabled,
                "min_samples": self.learning.min_samples,
                "model_version": self.learning.model_version,
            },
        }

    # -- constructors -------------------------------------------------------
    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, Any],
        *,
        base_dir: Path | None = None,
        env_file: Path | None = None,
        env_file_loaded: bool = False,
    ) -> "Config":
        """Build a Config from a plain mapping (used by tests and by ``load``)."""
        root = Path(base_dir) if base_dir is not None else PROJECT_ROOT

        app_name = _parse_str("APP_NAME", values.get("APP_NAME"), default="QuantDeck")
        # DEFAULT_TIMEFRAME has a documented default; SYMBOLS deliberately does
        # not, because which instruments get recorded must be an explicit choice.
        default_timeframe = parse_timeframe(
            _parse_str("DEFAULT_TIMEFRAME", values.get("DEFAULT_TIMEFRAME"), default="M15"),
            key="DEFAULT_TIMEFRAME",
        )
        sync_timeframes = parse_timeframes(
            values.get("SYNC_TIMEFRAMES"),
            key="SYNC_TIMEFRAMES",
            fallback=default_timeframe,
        )

        database_path = _resolve_path(
            root, _parse_str("DATABASE_PATH", values.get("DATABASE_PATH"), default="data/quantdeck.db")
        )
        log_path = _resolve_path(
            root, _parse_str("LOG_PATH", values.get("LOG_PATH"), default="logs/quantdeck.log")
        )

        mt5_path_raw = _parse_str("MT5_PATH", values.get("MT5_PATH"))
        mt5_path = _resolve_path(root, mt5_path_raw) if mt5_path_raw else None

        mt5_login = _parse_int("MT5_LOGIN", values.get("MT5_LOGIN"))
        mt5_password = _parse_str("MT5_PASSWORD", values.get("MT5_PASSWORD"))
        mt5_server = _parse_str("MT5_SERVER", values.get("MT5_SERVER"))

        supplied = [
            name
            for name, value in (
                ("MT5_LOGIN", mt5_login),
                ("MT5_PASSWORD", mt5_password),
                ("MT5_SERVER", mt5_server),
            )
            if value
        ]
        if supplied and len(supplied) != 3:
            missing = sorted({"MT5_LOGIN", "MT5_PASSWORD", "MT5_SERVER"} - set(supplied))
            raise ConfigError(
                "Incomplete MT5 credentials: "
                + ", ".join(supplied)
                + " set but "
                + ", ".join(missing)
                + " missing. Set all three, or leave all three empty to use an "
                "already-authenticated terminal."
            )

        history_days = _parse_int("HISTORY_DAYS", values.get("HISTORY_DAYS"), default=365)
        if history_days is None or history_days <= 0:
            raise ConfigError("HISTORY_DAYS must be a positive whole number of days.")

        timeout_ms = _parse_int("MT5_TIMEOUT_MS", values.get("MT5_TIMEOUT_MS"), default=60_000)
        if timeout_ms is None or timeout_ms <= 0:
            raise ConfigError("MT5_TIMEOUT_MS must be a positive number of milliseconds.")

        offset_minutes = _parse_int(
            "MT5_SERVER_UTC_OFFSET", values.get("MT5_SERVER_UTC_OFFSET")
        )
        if offset_minutes is not None and abs(offset_minutes) > MAX_SERVER_UTC_OFFSET_MINUTES:
            raise ConfigError(
                f"MT5_SERVER_UTC_OFFSET must be within +/-{MAX_SERVER_UTC_OFFSET_MINUTES} "
                f"minutes, got {offset_minutes}. Use e.g. 180 for GMT+3, or leave it "
                "empty to measure the terminal clock automatically."
            )

        max_bars = _parse_int(
            "MT5_MAX_BARS_PER_REQUEST", values.get("MT5_MAX_BARS_PER_REQUEST"), default=50_000
        )
        if max_bars is None or max_bars <= 0:
            raise ConfigError("MT5_MAX_BARS_PER_REQUEST must be a positive number of bars.")

        log_level = (_parse_str("LOG_LEVEL", values.get("LOG_LEVEL"), default="INFO") or "INFO").upper()
        if log_level not in VALID_LOG_LEVELS:
            raise ConfigError(
                f"LOG_LEVEL {log_level!r} is invalid. Choose one of: {', '.join(VALID_LOG_LEVELS)}"
            )

        return cls(
            app_name=app_name or "QuantDeck",
            mt5_path=mt5_path,
            mt5_login=mt5_login,
            mt5_password=mt5_password,
            mt5_server=mt5_server,
            mt5_timeout_ms=timeout_ms,
            mt5_server_utc_offset=offset_minutes,
            database_path=database_path,
            log_path=log_path,
            default_timeframe=default_timeframe,
            sync_timeframes=sync_timeframes,
            history_days=history_days,
            symbols=parse_symbols(values.get("SYMBOLS")),
            mt5_max_bars_per_request=max_bars,
            signal=StrategySettings.from_mapping(values),
            learning=LearningSettings.from_mapping(values, base_dir=root),
            log_level=log_level,
            base_dir=root,
            env_file=env_file,
            env_file_loaded=env_file_loaded,
        )

    @classmethod
    def load(
        cls,
        env_file: str | os.PathLike[str] | None = None,
        *,
        base_dir: str | os.PathLike[str] | None = None,
        override: bool = False,
    ) -> "Config":
        """Load configuration from ``.env`` plus the process environment.

        Real environment variables take precedence over ``.env`` entries
        (``override=False``), which is what CI and ad-hoc overrides expect.

        A missing ``.env`` is not fatal: every setting has a safe default and
        credentials are optional, so the returned Config simply reports
        ``env_file_loaded = False``.
        """
        root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
        path = Path(env_file) if env_file is not None else DEFAULT_ENV_FILE
        path = path if path.is_absolute() else (root / path)

        loaded = False
        if path.is_file():
            loaded = bool(load_dotenv(path, override=override))

        values = {key: os.environ.get(key) for key in ENV_KEYS}
        return cls.from_mapping(
            values, base_dir=root, env_file=path, env_file_loaded=loaded
        )


#: Every configuration key QuantDeck reads. Public so tooling and tests can
#: isolate the process environment.
ENV_KEYS: tuple[str, ...] = (
    "APP_NAME",
    "MT5_PATH",
    "MT5_LOGIN",
    "MT5_PASSWORD",
    "MT5_SERVER",
    "MT5_TIMEOUT_MS",
    "MT5_SERVER_UTC_OFFSET",
    "DATABASE_PATH",
    "LOG_PATH",
    "DEFAULT_TIMEFRAME",
    "SYNC_TIMEFRAMES",
    "HISTORY_DAYS",
    "SYMBOLS",
    "MT5_MAX_BARS_PER_REQUEST",
    "LOG_LEVEL",
    *SIGNAL_ENV_KEYS,
    *LEARNING_ENV_KEYS,
)


def _resolve_path(root: Path, raw: str | None) -> Path:
    """Resolve a configured path relative to the project root."""
    if not raw:
        raise ConfigError("A required path setting is empty.")
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    return Path(os.path.normpath(candidate))
