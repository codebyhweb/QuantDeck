"""Historical dataset preparation and the data-quality gate (requirements 10, 11, 12, 61, 62, 66, 67, 71).

Everything the replay needs is loaded **once**, validated, and frozen before the
first decision. That matters for two reasons:

* correctness - a replay that reads the database per candle can see the database
  change underneath it, and §60 requires the same inputs to give the same answer;
* honesty - validating up front is what allows the run to be refused *before* it
  produces a misleading number instead of after.

**Timezones (requirement 12).** One timezone is used everywhere:

===================  =========================================
broker / MT5 server  UTC+3 for MetaQuotes-Demo, measured, not assumed
database             UTC, ``YYYY-MM-DD HH:MM:SS`` text
backtest             UTC
display              UTC, labelled
===================  =========================================

Phase 1 already converts server time to UTC on the way in, so this layer never
converts again. Re-converting would be the one way to shift candles into the
wrong day, so it deliberately has no offset to apply.

**Warm-up (requirements 66, 67).** A decision on the first day of the period is
only meaningful if the periods behind it exist. The load window therefore starts
before ``start`` by ``bars_to_load x timeframe`` for the *slowest* timeframe, and
the gate then requires ``min_bars_required`` closed bars to actually be present
for every timeframe at the first decision moment. Warm-up bars are loaded and
used, and never produce a trade of their own.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Mapping, Sequence

import pandas as pd

from app.analysis.candles import frame_from_candle_rows
from app.backtest.models import CandleBar, DataQuality, DatasetSnapshot
from app.errors import QuantDeckError
from app.services.validation import find_gaps, summarize_gaps, unexpected_missing_bars
from app.timeframes import normalize_timeframe, timeframe_delta
from app.timeutils import ensure_utc

#: A decision bar is included when its **close** falls inside the requested
#: period, so ``--start 2025-01-01 --end 2026-01-01`` means "decisions made
#: between midnight on those two dates" and could not include a decision that
#: happened before the period began.
DECISION_WINDOW_MODE = "bar close within [start, end]"


@dataclass(frozen=True, slots=True)
class DatasetRequest:
    """What dataset to prepare."""

    symbol: str
    timeframe: str
    start: datetime
    end: datetime
    context_timeframes: tuple[str, ...]
    #: Bars the indicators need before the first decision can be trusted.
    warmup_bars: int
    #: Bars to load per timeframe for full-quality analysis (>= warmup_bars).
    load_bars: int


@dataclass(slots=True)
class HistoricalDataset:
    """Validated frames plus the decision schedule, frozen for the whole run."""

    request: DatasetRequest
    frames: Mapping[str, pd.DataFrame]
    quality: Mapping[str, DataQuality]
    snapshot: DatasetSnapshot
    #: Open times of the entry-frame bars that produce a decision.
    decisions: tuple[datetime, ...]
    #: Load window actually requested, for the record.
    load_start: datetime
    load_end: datetime
    blocked: bool = False
    block_reasons: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def entry_frame(self) -> pd.DataFrame:
        return self.frames[self.request.timeframe]

    @property
    def loads(self) -> int:
        return len(self.decisions)


def _frame_hash(frames: Mapping[str, pd.DataFrame]) -> str:
    """A deterministic digest of the candle data actually used.

    Two runs over the same data must produce the same digest, so the digest is
    built from the values themselves rather than from anything that varies with
    time of execution (a file mtime or a row id would both be wrong).
    """
    digest = hashlib.sha256()
    for timeframe in sorted(frames):
        frame = frames[timeframe]
        digest.update(timeframe.encode())
        if frame.empty:
            continue
        digest.update(len(frame).to_bytes(8, "big"))
        for column in ("timestamp", "open", "high", "low", "close"):
            series = frame[column]
            if column == "timestamp":
                digest.update(series.astype("int64").to_numpy().tobytes())
            else:
                digest.update(series.astype("float64").round(10).to_numpy().tobytes())
    return digest.hexdigest()


def config_hash(payload: Mapping[str, Any]) -> str:
    """Requirement 61: a deterministic identifier for a run's configuration.

    Everything that can change a result goes in: strategy identity and settings,
    backtest settings, symbol, timeframe, period and warm-up. Anything that does
    not change a result (a timestamp, a path) is deliberately excluded, so two
    runs of the same study share a hash even on different days.
    """
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def warmup_lookback(
    *, timeframes: Sequence[str], warmup_bars: int
) -> timedelta:
    """How far before the start date to load.

    Driven by the **slowest** timeframe, because that is the one whose bars are
    scarcest: 300 H4 bars is 50 days, while 300 M15 bars is three. Sizing the
    lookback from the fastest timeframe would leave the H4 context short, and an
    EMA200 computed from too few bars is a number that looks plausible and means
    something else.
    """
    slowest = max(
        (timeframe_delta(normalize_timeframe(name)) for name in timeframes),
        default=timeframe_delta("M15"),
    )
    return slowest * int(warmup_bars)


def prepare_dataset(
    *,
    symbol: str,
    timeframe: str,
    start: datetime,
    end: datetime,
    context_timeframes: Sequence[str],
    warmup_bars: int,
    load_bars: int,
    read_frame: "callable[[str, datetime], pd.DataFrame]",
    assume_final_bars: bool = True,
) -> HistoricalDataset:
    """Load, validate and schedule one symbol's dataset.

    *read_frame* is called as ``read_frame(timeframe, cutoff)`` and must return a
    frame of candles that had opened at or before *cutoff*. Injecting it keeps
    this module free of SQLite and lets the whole gate be tested with fixtures.
    """
    key = normalize_timeframe(timeframe)
    contexts = tuple(normalize_timeframe(name) for name in context_timeframes)
    timeframes = (key, *contexts)
    start_utc = ensure_utc(start)
    end_utc = ensure_utc(end)
    if end_utc <= start_utc:
        raise QuantDeckError(
            f"The backtest period is empty: start {start_utc:%Y-%m-%d %H:%M} UTC is not "
            f"before end {end_utc:%Y-%m-%d %H:%M} UTC."
        )

    lookback = warmup_lookback(timeframes=timeframes, warmup_bars=load_bars)
    load_start = start_utc - lookback

    frames: dict[str, pd.DataFrame] = {}
    quality: dict[str, DataQuality] = {}
    notes: list[str] = []
    block_reasons: list[str] = []

    for name in timeframes:
        raw = read_frame(name, end_utc)
        if raw is None or raw.empty:
            block_reasons.append(f"{name}: no stored candles at all")
            continue

        frame = raw.sort_values("timestamp").copy()
        duplicates = int(frame["timestamp"].duplicated().sum())
        if duplicates:
            frame = frame.drop_duplicates(subset="timestamp", keep="last")
        step = timeframe_delta(name)
        before_start_mask = pd.to_datetime(frame["timestamp"], utc=True) + step <= start_utc
        before_start_count = int(before_start_mask.sum())
        after_load_start_mask = frame["timestamp"] >= pd.Timestamp(load_start)
        warmup_in_window = int((before_start_mask & after_load_start_mask).sum())

        if warmup_in_window < load_bars and before_start_count >= load_bars:
            cutoff_ts = frame.loc[before_start_mask, "timestamp"].iloc[-load_bars]
            frame = frame[frame["timestamp"] >= cutoff_ts]
        else:
            frame = frame[after_load_start_mask]
        frame = frame.reset_index(drop=True)
        if frame.empty:
            block_reasons.append(
                f"{name}: no stored candles in the load window from "
                f"{load_start:%Y-%m-%d} UTC"
            )
            continue

        invalid = _invalid_mask(frame)
        invalid_count = int(invalid.sum())
        if invalid_count:
            notes.append(
                f"{name}: {invalid_count} bar(s) with inconsistent OHLC were excluded "
                "from the analysis (not repaired - real market data is never silently "
                "rewritten)"
            )
            frame = frame[~invalid].reset_index(drop=True)

        timestamps = list(frame["timestamp"].dt.to_pydatetime())
        gaps = find_gaps(timestamps, name)
        _, unexpected, _ = summarize_gaps(gaps)

        step = timeframe_delta(name)
        warmup_available = sum(1 for stamp in timestamps if stamp + step <= start_utc)

        # ``created_at`` travels with the row through every filter above, so the
        # count below refers to exactly the bars that survived into the analysis.
        created_before_close = 0
        if "__created_at" in frame.columns:
            created = pd.to_datetime(frame["__created_at"], utc=True, errors="coerce")
            closes = pd.to_datetime(frame["timestamp"], utc=True) + step
            created_before_close = int((created < closes).sum())
            frame = frame.drop(columns=["__created_at"])

        frames[name] = frame
        quality[name] = DataQuality(
            symbol=symbol,
            timeframe=name,
            candles_loaded=len(frame) + invalid_count,
            first_timestamp=timestamps[0] if timestamps else None,
            last_timestamp=timestamps[-1] if timestamps else None,
            duplicates_removed=duplicates,
            invalid_ohlc=invalid_count,
            gap_count=len(gaps),
            unexpected_gaps=unexpected,
            missing_bars=unexpected_missing_bars(gaps),
            warmup_bars_available=warmup_available,
            warmup_bars_required=warmup_bars,
            bars_created_before_close=created_before_close,
        )

    # -- the gate ----------------------------------------------------------
    if key not in frames:
        block_reasons.append(f"{key}: the entry timeframe has no usable candles")
        decisions: tuple[datetime, ...] = ()
    else:
        decisions = _decision_schedule(frames[key], key, start_utc, end_utc)
        if not decisions:
            block_reasons.append(
                f"no {key} candle closes inside {start_utc:%Y-%m-%d} -> "
                f"{end_utc:%Y-%m-%d}; there is nothing to replay"
            )

    for name in timeframes:
        record = quality.get(name)
        if record is None:
            continue
        if record.invalid_ohlc and record.invalid_ohlc > 0:
            notes.append(
                f"{name}: {record.invalid_ohlc} invalid bar(s) excluded - the run "
                "proceeds over the remaining, structurally valid candles"
            )
        if not record.warmup_ok:
            block_reasons.append(
                f"{name}: only {record.warmup_bars_available} bar(s) closed before "
                f"{start_utc:%Y-%m-%d} but {record.warmup_bars_required} are required to "
                "compute the indicators. Extend the history with "
                "'python main.py sync-history' or move --start later."
            )
        if record.bars_created_before_close > 0:
            notes.append(
                f"{name}: {record.bars_created_before_close} bar(s) were first stored "
                "before the bar closed, so their stored high/low/close may be partial. "
                "Re-run 'python main.py sync-history --full' to refresh them if this "
                "range matters."
            )

    snapshot = DatasetSnapshot(
        symbol=symbol,
        timeframe=key,
        first_timestamp=quality[key].first_timestamp if key in quality else None,
        last_timestamp=quality[key].last_timestamp if key in quality else None,
        candle_count=sum(record.candles_loaded for record in quality.values()),
        hash=_frame_hash(frames),
    )

    return HistoricalDataset(
        request=DatasetRequest(
            symbol=symbol,
            timeframe=key,
            start=start_utc,
            end=end_utc,
            context_timeframes=contexts,
            warmup_bars=warmup_bars,
            load_bars=load_bars,
        ),
        frames=frames,
        quality=quality,
        snapshot=snapshot,
        decisions=decisions,
        load_start=load_start,
        load_end=end_utc,
        blocked=bool(block_reasons),
        block_reasons=tuple(block_reasons),
        notes=tuple(notes),
    )


def _invalid_mask(frame: pd.DataFrame) -> pd.Series:
    """Bars violating `high >= max(open, close)`, `low <= min(open, close)`, `high >= low`."""
    high, low = frame["high"], frame["low"]
    return (
        (high < low)
        | (high < frame["open"])
        | (high < frame["close"])
        | (low > frame["open"])
        | (low > frame["close"])
    )


def _decision_schedule(
    frame: pd.DataFrame, timeframe: str, start: datetime, end: datetime
) -> tuple[datetime, ...]:
    """Entry-frame bars whose close falls inside the requested period."""
    step = timeframe_delta(timeframe)
    closes = frame["timestamp"] + step
    mask = (closes >= pd.Timestamp(start)) & (closes <= pd.Timestamp(end))
    return tuple(frame.loc[mask, "timestamp"].dt.to_pydatetime())


def window_as_of(
    frame: pd.DataFrame, moment: datetime, needed: int
) -> pd.DataFrame:
    """The last *needed* bars of *frame* that had **opened** at or before *moment*.

    Mirrors Phase 2's ``CandleRepository.latest_candles(..., as_of=moment)``
    exactly - "opened by" rather than "closed by" - because ``build_context``
    applies the closed-candle rule itself. Reproducing the *same* window is what
    makes a Phase 3 decision identical to the Phase 2 decision for the same
    candle; a different window is the one way to get a different score from the
    same strategy and the same data.

    Uses a binary search rather than a boolean mask, because this runs once per
    decision per timeframe and a mask would copy the whole frame every time.
    """
    if frame.empty or needed <= 0:
        return frame.iloc[0:0]
    index = int(frame["timestamp"].searchsorted(pd.Timestamp(moment), side="right"))
    if index <= 0:
        return frame.iloc[0:0]
    start = max(0, index - int(needed))
    return frame.iloc[start:index]


def bars_of(frame: pd.DataFrame) -> list[CandleBar]:
    """Convert a frame into value objects the simulator understands."""
    return [
        CandleBar(
            timestamp=record["timestamp"],
            open=float(record["open"]),
            high=float(record["high"]),
            low=float(record["low"]),
            close=float(record["close"]),
            spread=float(record.get("spread") or 0.0),
        )
        for record in frame.to_dict("records")
    ]


def load_frame_from_repository(
    repos: Any, symbol: str, timeframe: str
) -> "callable[[str, datetime], pd.DataFrame]":
    """Build a ``read_frame`` callable backed by the candle repository.

    Returns frames that include the row's ``created_at`` in a private column so
    the quality report can count bars that were stored before they closed. The
    private column is dropped before the frame reaches the analysis layer, so
    Phase 2 sees exactly the columns it always saw.
    """

    def read_frame(name: str, cutoff: datetime) -> pd.DataFrame:
        """Read the newest bounded window of candles that had opened by *cutoff*.

        The read is bounded in *bars* rather than in days, so its cost does not
        depend on how much history the database happens to hold. The load window
        is trimmed afterwards by :func:`prepare_dataset`.
        """
        rows = repos.candles.latest_candles(
            symbol, name, limit=_read_limit(name), as_of=cutoff
        )
        if not rows:
            return frame_from_candle_rows(rows)
        frame = frame_from_candle_rows(rows)
        # Private provenance column: consumed by the quality report, dropped from
        # the frame before it reaches the analysis layer.
        frame["__created_at"] = pd.to_datetime(
            [getattr(row, "created_at", None) for row in rows], utc=True, errors="coerce"
        )
        return frame

    return read_frame


#: Bars to read per timeframe when preparing a dataset. Chosen to cover a decade
#: of any supported timeframe while keeping a bounded read: the load window is
#: trimmed afterwards, so reading "too many" costs one indexed query and no memory.
_READ_LIMITS: dict[str, int] = {
    "M1": 400_000,
    "M5": 200_000,
    "M15": 120_000,
    "M30": 80_000,
    "H1": 60_000,
    "H4": 40_000,
    "D1": 20_000,
}


def _read_limit(timeframe: str) -> int:
    return _READ_LIMITS.get(normalize_timeframe(timeframe), 120_000)


__all__ = [
    "DECISION_WINDOW_MODE",
    "DatasetRequest",
    "DatasetSnapshot",
    "HistoricalDataset",
    "bars_of",
    "config_hash",
    "load_frame_from_repository",
    "prepare_dataset",
    "warmup_lookback",
    "window_as_of",
]
