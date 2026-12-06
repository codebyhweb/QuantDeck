"""Canonical timeframe names and durations.

Deliberately free of any MetaTrader 5 import so that configuration parsing,
validation and unit tests work on machines where MT5 is not installed. The
mapping from these names to the ``mt5.TIMEFRAME_*`` constants lives in
``app.mt5.market_data``.
"""

from __future__ import annotations

from datetime import timedelta

#: Broker-agnostic timeframe name -> duration of one bar in seconds.
TIMEFRAME_SECONDS: dict[str, int] = {
    "M1": 60,
    "M5": 300,
    "M15": 900,
    "M30": 1_800,
    "H1": 3_600,
    "H4": 14_400,
    "D1": 86_400,
}

#: Timeframes in ascending order - used for help text and error messages.
TIMEFRAMES: tuple[str, ...] = tuple(TIMEFRAME_SECONDS)


def normalize_timeframe(name: str) -> str:
    """Upper-case and strip a timeframe name (``" m15 "`` -> ``"M15"``)."""
    return str(name).strip().upper()


def is_valid_timeframe(name: str) -> bool:
    """Return True when *name* is one of the supported timeframe names."""
    return normalize_timeframe(name) in TIMEFRAME_SECONDS


def timeframe_seconds(name: str) -> int:
    """Duration of one bar of *name*, in seconds.

    Raises:
        ValueError: if the timeframe is not supported.
    """
    key = normalize_timeframe(name)
    try:
        return TIMEFRAME_SECONDS[key]
    except KeyError:  # pragma: no cover - defensive
        raise ValueError(
            f"Unsupported timeframe {name!r}. Supported: {', '.join(TIMEFRAMES)}"
        ) from None


def timeframe_delta(name: str) -> timedelta:
    """Duration of one bar of *name* as a :class:`datetime.timedelta`."""
    return timedelta(seconds=timeframe_seconds(name))
