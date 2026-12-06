"""Multi-timeframe market context.

Phase-2 requirement 18. For every signal the engine analyses:

* the **entry** timeframe (default M15) - the bar the signal is attached to;
* each configured **context** timeframe (default H4 then H1), strongest first.

Look-ahead discipline
---------------------
The H4 and H1 series in the database always contain a partially formed final bar.
Reading "the latest H1 candle" without filtering therefore imports the future into
the present. Every context frame is passed through
:func:`app.analysis.candles.truncate_to_moment` with the entry candle's **close**
time, so only bars that had already completed when the signal bar closed can
influence the result.

Worked example: the M15 bar stamped 10:15 closes at 10:30. The H1 bar that opened
at 10:00 is still forming at 10:30, so it is dropped; the H1 bar used is the one
stamped 09:00, which closed at 10:00. A 10-minute-old H1 view is the honest
picture of what was knowable at 10:30.

Nothing in this module reads a clock to make a decision. ``now`` is always passed
in, so tests and backtests can place the engine at an arbitrary instant and get a
reproducible answer; ``generated_at`` is only a provenance stamp recording when the
analysis ran, and it is deliberately excluded from the stored snapshot so that two
runs over identical candles are byte-identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping

import pandas as pd

from app.analysis.candles import (
    HistoryCheck,
    candle_close_time,
    check_history,
    closed_candles,
    truncate_to_moment,
)
from app.analysis.indicators import (
    IndicatorSnapshot,
    InsufficientDataError,
    compute_indicators,
)
from app.analysis.levels import LevelContext, analyze_levels
from app.analysis.momentum import MomentumAnalysis, analyze_momentum
from app.analysis.structure import MarketStructure, analyze_structure
from app.analysis.trend import TrendAnalysis, analyze_trend
from app.analysis.volatility import VolatilityAnalysis, analyze_volatility
from app.logging_config import get_logger
from app.signals.settings import StrategySettings
from app.timeutils import ensure_utc, utc_now

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True, eq=False)
class TimeframeAnalysis:
    """Everything the engine knows about one timeframe at one candle.

    ``eq=False`` because instances carry a :class:`pandas.DataFrame`, whose
    ``__eq__`` returns an element-wise frame rather than a boolean.
    """

    timeframe: str
    bars: int
    first_timestamp: datetime | None
    last_timestamp: datetime | None
    frame: pd.DataFrame
    snapshot: IndicatorSnapshot
    trend: TrendAnalysis
    momentum: MomentumAnalysis
    volatility: VolatilityAnalysis
    structure: MarketStructure
    levels: LevelContext
    history: HistoryCheck

    @property
    def available(self) -> bool:
        """True when this timeframe carries enough data to be acted upon."""
        return self.history.ok and self.trend.available

    def describe(self) -> str:
        return (
            f"{self.timeframe}: trend={self.trend.label or 'unknown'} "
            f"structure={self.structure.label} bars={self.bars}"
        )


@dataclass(frozen=True, slots=True)
class MarketContext:
    """The complete, immutable input a strategy receives.

    Requirement 39: this object is the snapshot that gets persisted with the
    signal. Recomputing it later must not be necessary, and must not be able to
    change a stored signal.
    """

    symbol: str
    signal_timeframe: str
    #: Open time of the entry candle the signal is attached to.
    candle_timestamp: datetime
    #: Close time of that candle - the instant the signal is decided.
    signal_moment: datetime
    generated_at: datetime
    price: float
    entry: TimeframeAnalysis
    contexts: tuple[TimeframeAnalysis, ...]
    #: Data-availability problems (NOT trading conditions). Non-empty means the
    #: engine must refuse to signal.
    problems: tuple[str, ...] = ()
    #: Symbol metadata, used for spread conversion and price formatting.
    digits: int = 5
    point: float = 0.00001
    #: Spread of the entry candle, in points (broker-native units).
    spread_points: float | None = None
    #: When the most recent usable sync of the entry timeframe completed.
    #: ``None`` when there is no sync record at all, i.e. unknown rather than bad.
    last_sync_completed_at: datetime | None = None

    @property
    def entry_bar_closed_at(self) -> datetime:
        """The instant the entry candle completed."""
        return candle_close_time(self.candle_timestamp, self.signal_timeframe)

    @property
    def entry_bar_is_final(self) -> bool | None:
        """Whether the entry candle's stored values are known to be complete.

        A bar can be captured by a sync *before* it closes, leaving a partial
        high/low/close that wall-clock logic alone would happily treat as closed.
        The signal engine must not act on that. This is decidable from the sync
        audit trail: a sync that finished at or after the bar's close time must
        have fetched the finished bar.

        Returns ``True`` when confirmed, ``False`` when a sync is known to be too
        old, and ``None`` when there is no evidence either way (no sync records at
        all), which is reported as a warning rather than a veto.
        """
        if self.last_sync_completed_at is None:
            return None
        return self.last_sync_completed_at >= self.entry_bar_closed_at

    @property
    def complete(self) -> bool:
        """True when every timeframe had enough closed data."""
        return not self.problems and all(analysis.available for analysis in self.all_timeframes)

    @property
    def all_timeframes(self) -> tuple[TimeframeAnalysis, ...]:
        return (self.entry, *self.contexts)

    def by_timeframe(self, timeframe: str) -> TimeframeAnalysis | None:
        for analysis in self.all_timeframes:
            if analysis.timeframe == timeframe:
                return analysis
        return None

    def trend_label(self, timeframe: str) -> str | None:
        analysis = self.by_timeframe(timeframe)
        return None if analysis is None else analysis.trend.label

    @property
    def trend_map(self) -> dict[str, str | None]:
        """``{timeframe: trend label}`` for every analysed timeframe."""
        return {analysis.timeframe: analysis.trend.label for analysis in self.all_timeframes}

    # -- storage mapping ---------------------------------------------------
    #: The schema names its trend columns after the default H4/H1/M15 setup.
    #: When CONTEXT_TIMEFRAMES is customised these follow the configured order,
    #: and ``trends_json`` in the snapshot keeps the unambiguous mapping.
    @property
    def higher_trend(self) -> str | None:
        return self.contexts[0].trend.label if self.contexts else None

    @property
    def intermediate_trend(self) -> str | None:
        return self.contexts[1].trend.label if len(self.contexts) > 1 else None

    @property
    def entry_trend(self) -> str | None:
        return self.entry.trend.label

    @property
    def spread_instrument_units(self) -> float | None:
        """Spread converted to price units (``points * point``)."""
        if self.spread_points is None:
            return None
        return float(self.spread_points) * float(self.point)

    def describe(self) -> list[str]:
        """Human-readable multi-timeframe summary."""
        lines = []
        for analysis in self.all_timeframes:
            lines.append(
                f"{analysis.timeframe}: {analysis.trend.label or 'unknown'}"
                f" | {analysis.structure.describe()}"
            )
        return lines


def analyze_timeframe(
    timeframe: str,
    frame: pd.DataFrame,
    settings: StrategySettings,
) -> TimeframeAnalysis:
    """Run every analysis on one already-closed timeframe frame."""
    history = check_history(frame, settings.min_bars_required(), timeframe)
    if frame.empty:
        raise InsufficientDataError(f"{timeframe}: no closed candles available.")

    indicator_frame = compute_indicators(frame, settings)
    snapshot = IndicatorSnapshot.from_row(indicator_frame.iloc[-1])

    trend = analyze_trend(snapshot)
    momentum = analyze_momentum(snapshot, settings)
    volatility = analyze_volatility(snapshot, settings)
    structure = analyze_structure(indicator_frame, settings, eval_index=len(frame) - 1)
    levels = analyze_levels(snapshot.close, structure, snapshot.atr)

    return TimeframeAnalysis(
        timeframe=timeframe,
        bars=len(frame),
        first_timestamp=frame["timestamp"].iloc[0].to_pydatetime(),
        last_timestamp=frame["timestamp"].iloc[-1].to_pydatetime(),
        frame=frame,
        snapshot=snapshot,
        trend=trend,
        momentum=momentum,
        volatility=volatility,
        structure=structure,
        levels=levels,
        history=history,
    )


def build_context(
    symbol: str,
    frames: Mapping[str, pd.DataFrame],
    settings: StrategySettings,
    now: datetime,
    *,
    digits: int = 5,
    point: float = 0.00001,
    last_sync_completed_at: datetime | None = None,
) -> MarketContext:
    """Assemble the multi-timeframe context from raw candle frames.

    *frames* must contain an entry for the signal timeframe and for every
    configured context timeframe. Frames may contain a forming final bar; it is
    removed here.

    *last_sync_completed_at* is the completion time of the most recent usable
    sync of the entry timeframe, used to decide whether the entry bar's stored
    values are final (see :attr:`MarketContext.entry_bar_is_final`). Callers that
    load data from the database should supply it; callers that build frames
    in-process legitimately leave it ``None`` (unknown).

    Raises:
        InsufficientDataError: if the entry timeframe has no closed candle at all
            (a signal cannot be anchored to a bar that does not exist yet).
    """
    moment = ensure_utc(now)
    entry_timeframe = settings.signal_timeframe
    if entry_timeframe not in frames:
        raise InsufficientDataError(f"No candle data supplied for the signal timeframe {entry_timeframe}.")

    entry_closed = closed_candles(frames[entry_timeframe], entry_timeframe, moment)
    if entry_closed.empty:
        raise InsufficientDataError(
            f"{symbol} {entry_timeframe}: no closed candle at or before "
            f"{moment.strftime('%Y-%m-%d %H:%M')} UTC. Run 'python main.py sync-history'."
        )

    entry_candle = entry_closed.iloc[-1]
    candle_timestamp = entry_candle["timestamp"].to_pydatetime()
    signal_at = candle_close_time(candle_timestamp, entry_timeframe)

    entry = analyze_timeframe(entry_timeframe, entry_closed, settings)

    contexts: list[TimeframeAnalysis] = []
    problems: list[str] = []

    for timeframe in settings.context_timeframes:
        raw = frames.get(timeframe)
        if raw is None or raw.empty:
            problems.append(f"{timeframe}: no candle data stored")
            continue

        usable = truncate_to_moment(raw, timeframe, signal_at)
        if usable.empty:
            problems.append(
                f"{timeframe}: no candle had closed by "
                f"{signal_at.strftime('%Y-%m-%d %H:%M')} UTC"
            )
            continue

        analysis = analyze_timeframe(timeframe, usable, settings)
        contexts.append(analysis)
        if not analysis.history.ok:
            problems.append(analysis.history.describe())

    if not entry.history.ok:
        problems.append(entry.history.describe())

    spread_points: float | None
    if "spread" in entry_closed.columns:
        spread_points = float(entry_candle["spread"])
    else:  # pragma: no cover - the frame builder always provides the column
        spread_points = None

    context = MarketContext(
        symbol=symbol,
        signal_timeframe=entry_timeframe,
        candle_timestamp=candle_timestamp,
        signal_moment=signal_at,
        generated_at=utc_now(),
        price=entry.snapshot.close,
        entry=entry,
        contexts=tuple(contexts),
        problems=tuple(problems),
        digits=int(digits),
        point=float(point),
        spread_points=spread_points,
        last_sync_completed_at=last_sync_completed_at,
    )
    logger.debug(
        "Context for %s %s at %s: %s",
        symbol,
        entry_timeframe,
        candle_timestamp.strftime("%Y-%m-%d %H:%M"),
        ", ".join(context.describe()),
    )
    return context


__all__ = [
    "MarketContext",
    "TimeframeAnalysis",
    "analyze_timeframe",
    "build_context",
]
