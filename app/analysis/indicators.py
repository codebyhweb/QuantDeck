"""Technical indicator engine.

Every value here is calculated from the supplied candle frame. Nothing is
hardcoded, looked up, or carried over from a previous call, so calling these
functions twice with the same input always produces the same output
(Phase-2 requirement 22: the score must be reproducible).

Conventions
-----------
**Missing is not zero.** When an indicator cannot be computed - too little
history, a division by zero, a gap in the input - the result is ``NaN``. The
public helpers in :mod:`app.analysis.indicators` never substitute ``0``, because
``RSI = 0`` means "maximally oversold" while ``RSI = NaN`` means "unknown", and
conflating the two would silently generate signals from no data
(Phase-2 requirement 10).

**Wilder smoothing.** RSI, ATR and ADX use Wilder's recursive smoothing
(``alpha = 1 / period``), which is what MT5 and the classic literature use. This
implementation seeds that recursion from the first available value rather than
from an SMA of the first ``period`` values; both converge to the same numbers,
and the recursive form is the one that can be evaluated bar-by-bar without
losing the first ``period`` bars.

**Alignment.** Every returned series is indexed identically to the input frame,
so ``series.iloc[-1]`` is always the most recent bar and no shifting is hidden
inside the functions. Callers are responsible for passing a frame that already
ends at a closed candle - see :mod:`app.analysis.candles`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from app.errors import QuantDeckError
from app.signals.settings import StrategySettings

#: Columns that must exist before any indicator can be calculated.
REQUIRED_COLUMNS: tuple[str, ...] = ("timestamp", "open", "high", "low", "close")


class InsufficientDataError(QuantDeckError):
    """Raised when a frame is too small for the configured indicator periods.

    Deliberately a :class:`~app.errors.QuantDeckError` rather than a bare
    ``ValueError``: the CLI catches QuantDeck errors and prints one readable line,
    while anything else is reported as an unexpected crash with a traceback. A
    missing-history problem is an ordinary, expected condition - the usual answer
    is "run sync-history" - so it must not look like a bug in QuantDeck.
    """


# ---------------------------------------------------------------------------
# Primitive smoothing helpers
# ---------------------------------------------------------------------------
def wilder_smoothing(series: pd.Series, period: int) -> pd.Series:
    """Wilder's recursive average (``alpha = 1 / period``).

    Used by RSI, ATR and ADX. Equivalent to an EMA with a slower decay, which is
    why it is written once here instead of three times inline.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average.

    ``adjust=False`` uses the recursive form, so bar *n* depends only on bars
    ``<= n``. The ``adjust=True`` variant would weight the whole history
    differently, which is fine mathematically but makes the value depend on how
    much history happens to be loaded - and therefore not reproducible.

    ``min_periods=period`` leaves the first ``period - 1`` values ``NaN``. That is
    the honest answer rather than a convenience: an EMA200 computed from 40 bars
    is the recursive seed, not a 200-period average, and reporting it as a number
    would let a trend be classified from history that cannot support the claim.
    Callers therefore get ``None`` from the snapshot and the engine refuses to
    signal, instead of silently acting on a meaningless value.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


# ---------------------------------------------------------------------------
# Individual indicators
# ---------------------------------------------------------------------------
def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder).

    Two boundary cases have no single textbook answer and are resolved
    explicitly so the result is deterministic:

    * no losses at all over the period -> ``100`` (the usual convention);
    * no gains *and* no losses (a perfectly flat series) -> ``50``, i.e. "no
      directional pressure". Returning 100 there would claim maximum bullish
      momentum from a series that never moved.
    """
    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)

    average_gain = wilder_smoothing(gains, period)
    average_loss = wilder_smoothing(losses, period)

    result = pd.Series(np.nan, index=close.index, dtype="float64")
    usable = average_gain.notna() & average_loss.notna()

    no_loss = usable & (average_loss == 0.0)
    flat = no_loss & (average_gain == 0.0)
    pure_gain = no_loss & (average_gain > 0.0)
    normal = usable & (average_loss > 0.0)

    result[flat] = 50.0
    result[pure_gain] = 100.0
    relative_strength = average_gain[normal] / average_loss[normal]
    result[normal] = 100.0 - (100.0 / (1.0 + relative_strength))
    return result


def macd(
    close: pd.Series, *, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """Moving Average Convergence Divergence.

    Returns a frame with ``macd``, ``macd_signal`` and ``macd_histogram``.
    The histogram is ``macd - macd_signal``, the conventional definition.
    """
    if fast >= slow:
        raise ValueError(f"MACD fast ({fast}) must be smaller than slow ({slow})")
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    return pd.DataFrame(
        {
            "macd": macd_line,
            "macd_signal": signal_line,
            "macd_histogram": macd_line - signal_line,
        },
        index=close.index,
    )


def true_range(frame: pd.DataFrame) -> pd.Series:
    """True Range: the greatest of the three classic spans.

    The first bar has no previous close, so it uses ``high - low``.
    """
    high = frame["high"]
    low = frame["low"]
    previous_close = frame["close"].shift(1)
    ranges = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1)


def atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range (Wilder-smoothed true range)."""
    return wilder_smoothing(true_range(frame), period)


def adx(frame: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Average Directional Index with its ``+DI`` / ``-DI`` components.

    This is the standard Wilder construction: directional movement is smoothed,
    normalised by ATR into ``+DI``/``-DI``, and the absolute DI spread becomes
    ``DX``, which is then smoothed into ADX. ADX measures trend *strength* only -
    it is direction-agnostic by design, which is why the strategy never reads it
    as bullish or bearish.

    Two edge cases are separated, because conflating them would misinform:

    * **no history yet** (ATR undefined) -> ``NaN``, i.e. "unknown";
    * **a market with no range at all** (ATR exactly 0) -> ``+DI = -DI = 0`` and
      ``ADX = 0``, i.e. "no trend". That is the truthful description of a flat
      market, and reporting ``NaN`` there would be needlessly vague.
    """
    high = frame["high"]
    low = frame["low"]

    upward = high.diff()
    downward = -low.diff()

    # First bar: no movement to measure.
    upward = upward.fillna(0.0)
    downward = downward.fillna(0.0)

    plus_dm = pd.Series(
        np.where((upward > downward) & (upward > 0.0), upward, 0.0), index=frame.index
    )
    minus_dm = pd.Series(
        np.where((downward > upward) & (downward > 0.0), downward, 0.0), index=frame.index
    )

    average_range = atr(frame, period)
    smoothed_plus = wilder_smoothing(plus_dm, period)
    smoothed_minus = wilder_smoothing(minus_dm, period)

    known = average_range.notna()
    has_range = known & (average_range > 0.0)

    plus_di = pd.Series(0.0, index=frame.index, dtype="float64")
    minus_di = pd.Series(0.0, index=frame.index, dtype="float64")
    plus_di[has_range] = 100.0 * smoothed_plus[has_range] / average_range[has_range]
    minus_di[has_range] = 100.0 * smoothed_minus[has_range] / average_range[has_range]

    di_sum = plus_di + minus_di
    dx = pd.Series(
        np.where(di_sum > 0.0, 100.0 * (plus_di - minus_di).abs() / di_sum, 0.0),
        index=frame.index,
    )
    # Undefined until ATR exists, regardless of the range.
    dx[~known] = np.nan
    plus_di[~known] = np.nan
    minus_di[~known] = np.nan

    result = pd.DataFrame(
        {"plus_di": plus_di, "minus_di": minus_di, "adx": wilder_smoothing(dx, period)}
    )
    return result


def volume_ratio(tick_volume: pd.Series, period: int = 20) -> pd.Series:
    """Current tick volume relative to its recent average.

    Context only. For FX the ``tick_volume`` column counts price updates, not
    traded contracts, so this is a *relative activity* measure and is never
    presented as exchange volume (Phase-2 requirement 9).
    """
    baseline = tick_volume.rolling(window=period, min_periods=period).mean()
    return tick_volume / baseline.replace(0.0, np.nan)


# ---------------------------------------------------------------------------
# Frame-level calculation
# ---------------------------------------------------------------------------
#: Indicator columns added by :func:`compute_indicators`.
INDICATOR_COLUMNS: tuple[str, ...] = (
    "ema_fast",
    "ema_slow",
    "ema_long",
    "rsi",
    "macd",
    "macd_signal",
    "macd_histogram",
    "atr",
    "adx",
    "plus_di",
    "minus_di",
    "volume_ratio",
)


def compute_indicators(frame: pd.DataFrame, settings: StrategySettings) -> pd.DataFrame:
    """Return a copy of *frame* with every configured indicator appended.

    The input frame is not modified. Row order and index are preserved exactly,
    so indicator values stay aligned with their candles - a property the tests
    assert directly, because a silent index reset here would shift every value by
    one bar and poison every downstream decision.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Candle frame is missing required column(s): {', '.join(missing)}")
    if frame.empty:
        raise InsufficientDataError("Cannot calculate indicators on an empty frame.")

    result = frame.copy()
    close = result["close"]

    result["ema_fast"] = ema(close, settings.ema_fast)
    result["ema_slow"] = ema(close, settings.ema_slow)
    result["ema_long"] = ema(close, settings.ema_long)
    result["rsi"] = rsi(close, settings.rsi_period)

    macd_frame = macd(
        close,
        fast=settings.macd_fast,
        slow=settings.macd_slow,
        signal=settings.macd_signal,
    )
    result["macd"] = macd_frame["macd"]
    result["macd_signal"] = macd_frame["macd_signal"]
    result["macd_histogram"] = macd_frame["macd_histogram"]

    result["atr"] = atr(result, settings.atr_period)

    adx_frame = adx(result, settings.adx_period)
    result["adx"] = adx_frame["adx"]
    result["plus_di"] = adx_frame["plus_di"]
    result["minus_di"] = adx_frame["minus_di"]

    if "tick_volume" in result.columns:
        result["volume_ratio"] = volume_ratio(result["tick_volume"], settings.rsi_period + 6)
    else:
        result["volume_ratio"] = np.nan

    # ATR as a share of price, so volatility is comparable across instruments
    # (requirement 16). Guarded because a zero close would make this infinite.
    result["atr_percent"] = np.where(
        close > 0, (result["atr"] / close) * 100.0, np.nan
    )
    return result


def _optional(value: object) -> float | None:
    """Convert a possibly-NaN scalar into ``float`` or ``None``.

    ``None`` is the honest representation of "not available", and it is what
    makes the strategy able to refuse rather than guess.
    """
    if value is None:
        return None
    number = float(value)  # type: ignore[arg-type]
    if not np.isfinite(number):
        return None
    return number


@dataclass(frozen=True, slots=True)
class IndicatorSnapshot:
    """The indicator values at one specific candle.

    Built from a single row of an indicator frame, so a snapshot can never mix
    values from different bars.
    """

    timestamp: datetime
    close: float
    high: float
    low: float
    open: float

    ema_fast: float | None
    ema_slow: float | None
    ema_long: float | None
    rsi: float | None
    macd: float | None
    macd_signal: float | None
    macd_histogram: float | None
    atr: float | None
    adx: float | None
    plus_di: float | None
    minus_di: float | None
    atr_percent: float | None
    tick_volume: int
    real_volume: int
    spread: int
    volume_ratio: float | None

    @classmethod
    def from_row(cls, row: pd.Series) -> "IndicatorSnapshot":
        """Build a snapshot from one row of a frame produced by :func:`compute_indicators`."""
        return cls(
            timestamp=row["timestamp"].to_pydatetime()
            if hasattr(row["timestamp"], "to_pydatetime")
            else row["timestamp"],
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            ema_fast=_optional(row.get("ema_fast")),
            ema_slow=_optional(row.get("ema_slow")),
            ema_long=_optional(row.get("ema_long")),
            rsi=_optional(row.get("rsi")),
            macd=_optional(row.get("macd")),
            macd_signal=_optional(row.get("macd_signal")),
            macd_histogram=_optional(row.get("macd_histogram")),
            atr=_optional(row.get("atr")),
            adx=_optional(row.get("adx")),
            plus_di=_optional(row.get("plus_di")),
            minus_di=_optional(row.get("minus_di")),
            atr_percent=_optional(row.get("atr_percent")),
            tick_volume=int(row.get("tick_volume") or 0),
            real_volume=int(row.get("real_volume") or 0),
            spread=int(row.get("spread") or 0),
            volume_ratio=_optional(row.get("volume_ratio")),
        )

    @property
    def ema_stack(self) -> str:
        """Human description of the EMA ordering, used in explanations."""
        values = (self.ema_fast, self.ema_slow, self.ema_long)
        if any(value is None for value in values):
            return "unknown"
        fast, slow, long = values  # type: ignore[misc]
        if fast > slow > long:
            return "fast > slow > long"
        if fast > slow:
            return "fast > slow"
        if fast < slow < long:
            return "fast < slow < long"
        if fast < slow:
            return "fast < slow"
        return "flat"


__all__ = [
    "INDICATOR_COLUMNS",
    "InsufficientDataError",
    "IndicatorSnapshot",
    "REQUIRED_COLUMNS",
    "adx",
    "atr",
    "compute_indicators",
    "ema",
    "macd",
    "rsi",
    "true_range",
    "volume_ratio",
    "wilder_smoothing",
]
