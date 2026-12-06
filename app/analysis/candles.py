"""Candle frames and the closed-candle policy.

This module exists because of Phase-2 requirements 8, 43 and 44. Two rules are
enforced here and nowhere else, so they can be tested directly:

**Closed candles only.** A candle is only usable once its own period has ended.
The M15 candle stamped ``10:15`` covers ``10:15 -> 10:30``; at 10:20 it is still
forming and its high/low/close will change. Every signal therefore acts on the
most recent *completed* bar. Using a forming bar is repainting: the same instant
would produce a different signal a minute later.

**No future data in higher timeframes.** When an M15 candle closes at 10:30, the
H1 candle that opened at 10:00 does not close until 11:00. Its high/low/close at
10:30 are not final, so it must not inform the signal. :func:`truncate_to_moment`
drops any higher-timeframe bar that had not completed by the signal moment. This
is the multi-timeframe look-ahead trap: the H1 series in the database always
contains a partial final bar, and reading "the latest H1 candle" without this
filter leaks the future into the present.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from app.timeframes import timeframe_delta
from app.timeutils import ensure_utc

#: Column order for a candle frame. ``timestamp`` is first so a printed frame
#: reads like a chart.
FRAME_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "tick_volume",
    "spread",
    "real_volume",
)

_NUMERIC_COLUMNS = ("open", "high", "low", "close", "tick_volume", "spread", "real_volume")


def empty_frame() -> pd.DataFrame:
    """An empty frame with the right columns and dtypes."""
    frame = pd.DataFrame({column: pd.Series(dtype="float64") for column in _NUMERIC_COLUMNS})
    frame.insert(0, "timestamp", pd.Series(dtype="datetime64[ns, UTC]"))
    return frame[list(FRAME_COLUMNS)]


def frame_from_records(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Build a UTC-indexed candle frame from mappings.

    Rows are sorted ascending by timestamp and de-duplicated (keeping the last
    occurrence), because every downstream indicator assumes an evenly ordered
    series. Accepts both ``datetime`` values and the stored ``YYYY-MM-DD HH:MM:SS``
    text.
    """
    rows = [dict(record) for record in records]
    if not rows:
        return empty_frame()

    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    for column in _NUMERIC_COLUMNS:
        if column not in frame.columns:
            frame[column] = 0.0
    frame = frame[list(FRAME_COLUMNS)]

    frame = frame.sort_values("timestamp")
    frame = frame.drop_duplicates(subset="timestamp", keep="last")
    return frame.reset_index(drop=True)


def frame_from_candle_rows(rows: Sequence[Any]) -> pd.DataFrame:
    """Build a frame from :class:`app.database.repositories.CandleRow` objects."""
    return frame_from_records(
        {
            "timestamp": row.timestamp,
            "open": row.open,
            "high": row.high,
            "low": row.low,
            "close": row.close,
            "tick_volume": row.tick_volume,
            "spread": row.spread,
            "real_volume": row.real_volume,
        }
        for row in rows
    )


# ---------------------------------------------------------------------------
# Closed-candle policy
# ---------------------------------------------------------------------------
def candle_close_time(open_time: datetime, timeframe: str) -> datetime:
    """The instant a candle stamped *open_time* completes."""
    return ensure_utc(open_time) + timeframe_delta(timeframe)


def is_closed(open_time: datetime, timeframe: str, now: datetime) -> bool:
    """True when the candle stamped *open_time* has fully completed by *now*.

    A candle that closes exactly at *now* counts as closed: the boundary belongs
    to the finished bar.
    """
    return candle_close_time(open_time, timeframe) <= ensure_utc(now)


def latest_closed_timestamp(timeframe: str, now: datetime) -> datetime:
    """The open time of the most recent candle that has closed by *now*.

    Aligns *now* down to the timeframe grid. Used to state, in error messages,
    exactly which candle the engine expected to find.
    """
    moment = ensure_utc(now)
    seconds = int(timeframe_delta(timeframe).total_seconds())
    epoch = int(moment.timestamp())
    aligned = epoch - (epoch % seconds)
    # The bar starting at `aligned` has not closed yet, so step back one period.
    return datetime.fromtimestamp(aligned, tz=moment.tzinfo) - timeframe_delta(timeframe)


def truncate_to_moment(frame: pd.DataFrame, timeframe: str, moment: datetime) -> pd.DataFrame:
    """Drop every candle that had not closed by *moment*.

    This is the look-ahead guard for higher timeframes. See the module docstring.
    """
    if frame.empty:
        return frame
    cutoff = ensure_utc(moment)
    close_times = frame["timestamp"] + timeframe_delta(timeframe)
    keep = close_times <= cutoff
    return frame.loc[keep].reset_index(drop=True)


def closed_candles(frame: pd.DataFrame, timeframe: str, now: datetime) -> pd.DataFrame:
    """Frame restricted to candles that have closed by *now*.

    The forming (most recent) bar is dropped when it is still open. This is what
    makes a signal reproducible: re-running at any point inside the same M15
    period sees the same candle set and therefore the same score.
    """
    return truncate_to_moment(frame, timeframe, now)


def latest_closed_row(frame: pd.DataFrame, timeframe: str, now: datetime) -> pd.Series | None:
    """The most recent closed candle in *frame*, or ``None``."""
    closed = closed_candles(frame, timeframe, now)
    if closed.empty:
        return None
    return closed.iloc[-1]


@dataclass(frozen=True, slots=True)
class HistoryCheck:
    """Whether a frame holds enough closed bars for the configured periods."""

    ok: bool
    available: int
    required: int
    reason: str | None = None

    def describe(self) -> str:
        if self.ok:
            return f"{self.available} closed bar(s) available ({self.required} required)"
        return self.reason or f"only {self.available} of {self.required} required bar(s)"


def check_history(frame: pd.DataFrame, required: int, timeframe: str) -> HistoryCheck:
    """Verify *frame* holds at least *required* bars.

    The engine refuses to signal on insufficient history rather than producing an
    EMA200 computed from 40 bars, which would be a number that looks plausible and
    means something entirely different.
    """
    available = int(len(frame))
    if available >= required:
        return HistoryCheck(ok=True, available=available, required=required)
    return HistoryCheck(
        ok=False,
        available=available,
        required=required,
        reason=(
            f"{timeframe}: only {available} closed bar(s) available, "
            f"{required} required. Run 'python main.py sync-history' to download more history."
        ),
    )


def describe_frame(frame: pd.DataFrame, timeframe: str) -> str:
    """One-line summary of a frame's span, for logs and explanations."""
    if frame.empty:
        return f"{timeframe}: no closed candles"
    first = frame["timestamp"].iloc[0]
    last = frame["timestamp"].iloc[-1]
    last_close = candle_close_time(last.to_pydatetime(), timeframe)
    return (
        f"{timeframe}: {len(frame)} bar(s) "
        f"{first.strftime('%Y-%m-%d %H:%M')} -> {last.strftime('%Y-%m-%d %H:%M')} "
        f"(last closed at {last_close.strftime('%Y-%m-%d %H:%M')} UTC)"
    )


def signal_moment(open_time: datetime, timeframe: str) -> datetime:
    """The instant a signal based on the candle stamped *open_time* is decided.

    Equals that candle's close time, and is the cutoff every higher timeframe
    must respect.
    """
    return candle_close_time(open_time, timeframe)


def lookback_window(timeframe: str, bars: int) -> timedelta:
    """Span of *bars* bars of *timeframe*, used to bound database reads."""
    return timeframe_delta(timeframe) * max(1, int(bars))


__all__ = [
    "FRAME_COLUMNS",
    "HistoryCheck",
    "candle_close_time",
    "check_history",
    "closed_candles",
    "describe_frame",
    "empty_frame",
    "frame_from_candle_rows",
    "frame_from_records",
    "is_closed",
    "latest_closed_row",
    "latest_closed_timestamp",
    "lookback_window",
    "signal_moment",
    "truncate_to_moment",
]
