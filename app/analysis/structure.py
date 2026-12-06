"""Market structure: swing points, HH/HL/LH/LL and break of structure.

Phase-2 requirements 12, 13 and 44.

Swing definition (deterministic, no visual interpretation)
----------------------------------------------------------
With ``swing_left = L`` and ``swing_right = R``, bar ``i`` is a swing **high**
when ``high[i]`` is strictly greater than the highs of the ``L`` bars before it
and the ``R`` bars after it. A swing **low** is the mirror image. "Strictly
greater" is deliberate: allowing ties would let a flat plateau produce an
arbitrary number of swing points depending on iteration order, which would make
the output non-reproducible.

Confirmation and look-ahead
---------------------------
A swing at bar ``i`` cannot be known until bar ``i + R`` has closed - the rule
needs ``R`` bars *after* it. ``SwingPoint.confirmed_index`` records exactly that
earliest bar, and every consumer filters on it.

This has a consequence worth stating plainly, because it is the difference
between a backtest that works and one that lies:

* when a **live** signal is generated at bar ``L``, only swings with
  ``confirmed_index <= L`` may be used (requirement 44);
* a historical study labelling structure at bar ``i`` may use swings confirmed by
  ``i``, and no later ones.

An earlier version of a system like this typically reads "the last swing high" by
scanning the whole series, which silently imports the future. The ``confirmed_index``
filter is what prevents that, and :func:`analyze_structure` applies it by default.

Break of structure (BOS)
------------------------
BOS is defined mechanically against confirmed swings that were already known at
the evaluation bar:

* **bullish BOS** - the bar closes **above** the most recent confirmed swing high;
* **bearish BOS** - the bar closes **below** the most recent confirmed swing low.

The **close** is used, not the high or low, so a wick through a level that closes
back inside does not count as a break. If both conditions are somehow satisfied
(a gap), the more recent swing decides, because that is the structure actually
being broken.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from app.signals.settings import (
    STRUCTURE_BEARISH,
    STRUCTURE_BULLISH,
    STRUCTURE_RANGE,
    StrategySettings,
)

#: Swing kinds.
SWING_HIGH = "high"
SWING_LOW = "low"

#: BOS labels.
BOS_BULLISH = "bullish"
BOS_BEARISH = "bearish"


@dataclass(frozen=True, slots=True)
class SwingPoint:
    """A confirmed swing high or low."""

    index: int
    timestamp: datetime
    price: float
    kind: str
    #: Earliest bar index at which this swing is knowable (``index + swing_right``).
    confirmed_index: int

    @property
    def is_high(self) -> bool:
        return self.kind == SWING_HIGH

    @property
    def is_low(self) -> bool:
        return self.kind == SWING_LOW

    def describe(self) -> str:
        label = "swing high" if self.is_high else "swing low"
        return f"{label} {self.price:.5f} at {self.timestamp.strftime('%Y-%m-%d %H:%M')}"


def find_swings(frame: pd.DataFrame, left: int, right: int) -> list[SwingPoint]:
    """Locate every swing point in *frame*.

    Bars without a full ``L``/``R`` neighbourhood at the edge of the frame cannot
    be classified, so the first ``L`` and last ``R`` bars are skipped. That is not
    a limitation to work around: a point in the last ``R`` bars is genuinely
    unconfirmed.
    """
    if left < 1 or right < 1:
        raise ValueError("swing_left and swing_right must both be >= 1")
    count = len(frame)
    if count < left + right + 1:
        return []

    highs = frame["high"].to_numpy()
    lows = frame["low"].to_numpy()
    timestamps = frame["timestamp"]

    swings: list[SwingPoint] = []
    for index in range(left, count - right):
        window_high = highs[index - left : index + right + 1]
        if highs[index] == window_high.max() and (window_high == highs[index]).sum() == 1:
            swings.append(
                SwingPoint(
                    index=index,
                    timestamp=timestamps.iloc[index].to_pydatetime(),
                    price=float(highs[index]),
                    kind=SWING_HIGH,
                    confirmed_index=index + right,
                )
            )
            continue  # a single bar cannot be both a high and a low

        window_low = lows[index - left : index + right + 1]
        if lows[index] == window_low.min() and (window_low == lows[index]).sum() == 1:
            swings.append(
                SwingPoint(
                    index=index,
                    timestamp=timestamps.iloc[index].to_pydatetime(),
                    price=float(lows[index]),
                    kind=SWING_LOW,
                    confirmed_index=index + right,
                )
            )
    return swings


def confirmed_swings(swings: list[SwingPoint], upto_index: int) -> list[SwingPoint]:
    """Swings knowable at bar *upto_index* (the look-ahead filter)."""
    return [swing for swing in swings if swing.confirmed_index <= upto_index]


@dataclass(frozen=True, slots=True)
class MarketStructure:
    """Structure state at one candle."""

    available: bool
    label: str
    bos: str | None
    swing_highs: tuple[float, ...]
    swing_lows: tuple[float, ...]
    higher_high: bool | None
    higher_low: bool | None
    lower_high: bool | None
    lower_low: bool | None
    last_swing_high: SwingPoint | None
    last_swing_low: SwingPoint | None
    confirmed_count: int
    reason: str | None = None

    @property
    def bullish(self) -> bool:
        return self.label == STRUCTURE_BULLISH

    @property
    def bearish(self) -> bool:
        return self.label == STRUCTURE_BEARISH

    def describe(self) -> str:
        if not self.available:
            return f"structure unavailable ({self.reason})"
        parts = [self.label]
        if self.higher_high:
            parts.append("HH")
        if self.higher_low:
            parts.append("HL")
        if self.lower_high:
            parts.append("LH")
        if self.lower_low:
            parts.append("LL")
        if self.bos:
            parts.append(f"{self.bos} BOS")
        return "structure " + " / ".join(parts)


def analyze_structure(
    frame: pd.DataFrame,
    settings: StrategySettings,
    *,
    eval_index: int | None = None,
) -> MarketStructure:
    """Classify structure at ``eval_index`` (default: the last bar).

    *frame* must already contain **closed candles only**; the caller is
    responsible for that (see :mod:`app.analysis.candles`).
    """
    if frame.empty:
        return MarketStructure(
            available=False,
            label=STRUCTURE_RANGE,
            bos=None,
            swing_highs=(),
            swing_lows=(),
            higher_high=None,
            higher_low=None,
            lower_high=None,
            lower_low=None,
            last_swing_high=None,
            last_swing_low=None,
            confirmed_count=0,
            reason="no candles",
        )

    index = len(frame) - 1 if eval_index is None else min(eval_index, len(frame) - 1)
    all_swings = find_swings(frame, settings.swing_left, settings.swing_right)
    usable = confirmed_swings(all_swings, index)

    if not usable:
        return MarketStructure(
            available=False,
            label=STRUCTURE_RANGE,
            bos=None,
            swing_highs=(),
            swing_lows=(),
            higher_high=None,
            higher_low=None,
            lower_high=None,
            lower_low=None,
            last_swing_high=None,
            last_swing_low=None,
            confirmed_count=0,
            reason="no confirmed swing points yet",
        )

    highs = [swing for swing in usable if swing.is_high][-settings.swing_lookback :]
    lows = [swing for swing in usable if swing.is_low][-settings.swing_lookback :]

    higher_high = higher_low = lower_high = lower_low = None
    if len(highs) >= 2:
        higher_high = highs[-1].price > highs[-2].price
        lower_high = highs[-1].price < highs[-2].price
    if len(lows) >= 2:
        higher_low = lows[-1].price > lows[-2].price
        lower_low = lows[-1].price < lows[-2].price

    label = STRUCTURE_RANGE
    if higher_high is True and higher_low is True:
        label = STRUCTURE_BULLISH
    elif lower_high is True and lower_low is True:
        label = STRUCTURE_BEARISH
    elif higher_high is True and lower_low is True:
        # Expanding range: both a new high and a new low. Genuinely ambiguous, so
        # it is reported as a range rather than guessed at.
        label = STRUCTURE_RANGE

    close = float(frame["close"].iloc[index])
    bos = _detect_bos(highs, lows, close)

    return MarketStructure(
        available=True,
        label=label,
        bos=bos,
        swing_highs=tuple(swing.price for swing in highs),
        swing_lows=tuple(swing.price for swing in lows),
        higher_high=higher_high,
        higher_low=higher_low,
        lower_high=lower_high,
        lower_low=lower_low,
        last_swing_high=highs[-1] if highs else None,
        last_swing_low=lows[-1] if lows else None,
        confirmed_count=len(usable),
    )


def _detect_bos(
    highs: list[SwingPoint], lows: list[SwingPoint], close: float
) -> str | None:
    """Apply the documented BOS rule to already-confirmed swings."""
    last_high = highs[-1] if highs else None
    last_low = lows[-1] if lows else None

    broke_high = last_high is not None and close > last_high.price
    broke_low = last_low is not None and close < last_low.price

    if broke_high and broke_low:
        # Both can only be true across a gap. The more recent swing is the one
        # actually being broken.
        if last_high is not None and last_low is not None:
            return BOS_BULLISH if last_high.index > last_low.index else BOS_BEARISH
    if broke_high:
        return BOS_BULLISH
    if broke_low:
        return BOS_BEARISH
    return None


__all__ = [
    "BOS_BEARISH",
    "BOS_BULLISH",
    "SWING_HIGH",
    "SWING_LOW",
    "MarketStructure",
    "SwingPoint",
    "analyze_structure",
    "confirmed_swings",
    "find_swings",
]
