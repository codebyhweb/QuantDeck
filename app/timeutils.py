"""UTC-only time helpers.

Phase-1 requirement 31: UTC everywhere. Database timestamps, log timestamps and
in-memory ``datetime`` objects are all UTC. Timestamps are persisted as
``YYYY-MM-DD HH:MM:SS`` text, which sorts lexicographically and is directly
comparable in SQL, so ``ORDER BY timestamp`` and ``BETWEEN`` both work without
any conversion functions.
"""

from __future__ import annotations

from datetime import datetime, timezone

UTC = timezone.utc

#: Storage/display layout for timestamps (no offset suffix - always UTC).
DB_FORMAT = "%Y-%m-%d %H:%M:%S"


def utc_now() -> datetime:
    """Current time as a timezone-aware UTC datetime."""
    return datetime.now(tz=UTC)


def ensure_utc(value: datetime) -> datetime:
    """Return *value* as a timezone-aware UTC datetime.

    Naive datetimes are **assumed to be UTC** rather than reinterpreted as
    local time: MT5 hands out naïve values that are already UTC, and silently
    re-interpreting them through the machine timezone is the classic source of
    shifted candles.

    Raises:
        TypeError: if *value* is not a datetime.
    """
    if not isinstance(value, datetime):
        raise TypeError(f"Expected datetime, got {type(value).__name__}")
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def to_db(value: datetime | None) -> str | None:
    """Format a datetime for SQLite storage (UTC, second resolution)."""
    if value is None:
        return None
    return ensure_utc(value).strftime(DB_FORMAT)


def from_db(value: str | None) -> datetime | None:
    """Parse a SQLite timestamp back into an aware UTC datetime."""
    if value is None or value == "":
        return None
    return datetime.strptime(value, DB_FORMAT).replace(tzinfo=UTC)


def format_utc(value: datetime | None, *, suffix: bool = False) -> str:
    """Human-readable UTC timestamp for terminal output."""
    if value is None:
        return "-"
    text = ensure_utc(value).strftime(DB_FORMAT)
    return f"{text} UTC" if suffix else text


def format_duration(seconds: float) -> str:
    """Compact human duration, e.g. ``"1d 2h 3m"``."""
    seconds = max(0, int(seconds))
    days, rem = divmod(seconds, 86_400)
    hours, rem = divmod(rem, 3_600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d {hours}h {minutes}m"
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"
