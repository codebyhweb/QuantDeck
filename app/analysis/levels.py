"""Support and resistance from confirmed swing points.

Phase-2 requirement 17. No zones are drawn by hand and nothing is subjective:

* **nearest support** - the highest confirmed swing low below the current close;
* **nearest resistance** - the lowest confirmed swing high above the current close.

Only swings that were already confirmed at the evaluation bar are considered, so
the levels a signal reports are the ones visible at that moment. Distances are
reported in both price and ATR units: price alone cannot say whether a level is
"close", because 20 pips is far for a quiet EURUSD hour and near for gold.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.analysis.structure import MarketStructure, SwingPoint


@dataclass(frozen=True, slots=True)
class LevelContext:
    """Nearest support/resistance relative to a price."""

    available: bool
    price: float
    support: float | None
    resistance: float | None
    distance_to_support: float | None
    distance_to_resistance: float | None
    #: Distances expressed in ATR units (``None`` when ATR is unavailable).
    support_atr: float | None
    resistance_atr: float | None
    reason: str | None = None

    @property
    def has_support_below(self) -> bool:
        return self.support is not None

    @property
    def has_resistance_above(self) -> bool:
        return self.resistance is not None

    def describe(self) -> list[str]:
        if not self.available:
            return [f"support/resistance unavailable ({self.reason})"]

        lines: list[str] = []
        if self.support is not None:
            detail = f"nearest support {self.support:.5f} ({self.distance_to_support:.5f} below"
            detail += f", {self.support_atr:.2f} ATR)" if self.support_atr is not None else ")"
            lines.append(detail)
        else:
            lines.append("no confirmed support below price")

        if self.resistance is not None:
            detail = f"nearest resistance {self.resistance:.5f} ({self.distance_to_resistance:.5f} above"
            detail += f", {self.resistance_atr:.2f} ATR)" if self.resistance_atr is not None else ")"
            lines.append(detail)
        else:
            lines.append("no confirmed resistance above price")
        return lines


def analyze_levels(
    price: float,
    structure: MarketStructure,
    atr: float | None,
    *,
    swing_highs: tuple[float, ...] | None = None,
    swing_lows: tuple[float, ...] | None = None,
) -> LevelContext:
    """Find the nearest support below and resistance above *price*.

    *structure* must have been produced by
    :func:`app.analysis.structure.analyze_structure`, so its swings are already
    confirmation-filtered. The explicit ``swing_highs``/``swing_lows`` overrides
    exist so tests can supply a known set of levels without fabricating a frame.
    """
    highs = structure.swing_highs if swing_highs is None else swing_highs
    lows = structure.swing_lows if swing_lows is None else swing_lows

    if not highs and not lows:
        return LevelContext(
            available=False,
            price=price,
            support=None,
            resistance=None,
            distance_to_support=None,
            distance_to_resistance=None,
            support_atr=None,
            resistance_atr=None,
            reason="no confirmed swing points to derive levels from",
        )

    below = [level for level in lows if level < price]
    above = [level for level in highs if level > price]

    support = max(below) if below else None
    resistance = min(above) if above else None

    distance_support = None if support is None else price - support
    distance_resistance = None if resistance is None else resistance - price

    usable_atr = atr if atr is not None and atr > 0 else None
    return LevelContext(
        available=True,
        price=price,
        support=support,
        resistance=resistance,
        distance_to_support=distance_support,
        distance_to_resistance=distance_resistance,
        support_atr=None if (usable_atr is None or distance_support is None) else distance_support / usable_atr,
        resistance_atr=None
        if (usable_atr is None or distance_resistance is None)
        else distance_resistance / usable_atr,
    )


def nearest_levels(
    price: float, swings: list[SwingPoint]
) -> tuple[float | None, float | None]:
    """Convenience helper returning ``(support, resistance)`` from raw swings."""
    highs = tuple(swing.price for swing in swings if swing.is_high)
    lows = tuple(swing.price for swing in swings if swing.is_low)
    below = [level for level in lows if level < price]
    above = [level for level in highs if level > price]
    return (max(below) if below else None, min(above) if above else None)


__all__ = ["LevelContext", "analyze_levels", "nearest_levels"]
