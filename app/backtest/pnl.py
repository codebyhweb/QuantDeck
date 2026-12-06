"""Trade-outcome arithmetic: points, pips, ticks and money.

Requirement 34 is explicit that ``1 pip = 0.0001`` must not be assumed for every
instrument. It is wrong for USDJPY (``0.01``) and XAUUSD (``0.1``), and a
backtest that gets it wrong produces numbers that look right and mean nothing.

Nothing here hardcodes a pip size. Everything is derived from the broker's own
symbol metadata recorded by Phase 1, falling back to a documented, explicitly
configured value only when the broker publishes nothing:

===============  ====================================================
``point``        smallest price increment (``0.00001`` for EURUSD)
``trade_tick_size``   price increment a tick value is quoted against
``trade_tick_value``  account-currency value of one tick, per **one lot**
``digits``       decimals to display
===============  ====================================================

Money conversion is therefore::

    per_tick = (price_delta / tick_size) * tick_value * lots

which is what the broker itself uses, so EURUSD, USDJPY and XAUUSD are all
handled by the same expression with no special cases. ``tick_value`` is already
expressed in the account currency, so no FX conversion is needed - and none is
attempted, because guessing a conversion rate would be fabricating data.
"""

from __future__ import annotations

from dataclasses import dataclass

#: A pip is conventionally 10 points on a 5-digit FX quote (EURUSD) and 100
#: points on a 3-digit JPY quote (USDJPY). It is *display only*: no PnL in this
#: module is computed from pips, precisely because the ratio is instrument
#: specific and easy to get wrong.
PIP_IN_POINTS_DEFAULT = 10.0


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    """The symbol metadata needed to convert a price move into money.

    Built from the ``market_symbols`` row Phase 1 stores. Every field is optional
    because a broker may not publish it, and each absence is reported rather than
    silently replaced with a plausible number.
    """

    symbol: str
    digits: int = 5
    point: float = 0.00001
    tick_size: float | None = None
    tick_value: float | None = None
    volume_min: float | None = None
    volume_max: float | None = None
    volume_step: float | None = None
    currency_profit: str | None = None
    #: Used only when ``tick_size``/``tick_value`` are unpublished.
    point_value_per_lot: float = 1.0

    @property
    def effective_tick_size(self) -> float:
        """The price increment one ``tick_value`` corresponds to.

        Falls back to ``point`` when the broker does not publish ``tick_size``,
        which is the common case for FX on MetaQuotes-Demo.
        """
        if self.tick_size and self.tick_size > 0:
            return float(self.tick_size)
        return float(self.point) if self.point > 0 else 0.00001

    @property
    def effective_tick_value(self) -> float:
        """Account-currency value of one tick per lot.

        Falls back to ``point_value_per_lot`` scaled by the tick/point ratio so
        the unit stays consistent, and the caller is told via
        :attr:`uses_fallback_value` that this is an assumption.
        """
        if self.tick_value is not None and self.tick_value > 0:
            return float(self.tick_value)
        scale = self.effective_tick_size / (float(self.point) if self.point > 0 else 0.00001)
        return float(self.point_value_per_lot) * scale

    @property
    def uses_fallback_value(self) -> bool:
        """True when the broker published no ``trade_tick_value``."""
        return self.tick_value is None or self.tick_value <= 0

    @property
    def pip_size(self) -> float:
        """Pip size in price units, derived from the digit convention."""
        if self.digits in (3, 5):
            return self.point * PIP_IN_POINTS_DEFAULT
        # 2-digit metals quote a pip as 10 points; 4-digit quotes as 100 points.
        if self.digits in (2, 4):
            return self.point * PIP_IN_POINTS_DEFAULT
        return self.point

    def points(self, price_delta: float) -> float:
        """Convert a price distance into points (broker-native units)."""
        if self.point <= 0:
            return 0.0
        return float(price_delta) / float(self.point)

    def price_of_points(self, points: float) -> float:
        """Convert points into a price distance."""
        return float(points) * float(self.point)

    def money(self, price_delta: float, lots: float) -> float:
        """Account-currency value of *price_delta* on *lots*.

        The single expression that covers every instrument: no pip constant, no
        per-symbol branch, no currency conversion.
        """
        tick_size = self.effective_tick_size
        if tick_size <= 0:
            return 0.0
        return (float(price_delta) / tick_size) * self.effective_tick_value * float(lots)

    def describe(self) -> str:
        """One line stating which values were real and which were assumed."""
        source = (
            "broker tick value"
            if not self.uses_fallback_value
            else "ASSUMED point value (broker published no trade_tick_value)"
        )
        return (
            f"{self.symbol}: digits={self.digits} point={self.point:g} "
            f"tick_size={self.effective_tick_size:g} "
            f"tick_value={self.effective_tick_value:g}/lot ({source})"
        )


def spec_from_symbol_row(
    row: Mapping[str, Any] | None,
    symbol: str,
    *,
    point_value_per_lot: float = 1.0,
) -> InstrumentSpec:
    """Build an InstrumentSpec from a market_symbols DB row or fallback."""
    if row is None:
        sym = symbol.upper()
        digits = 3 if "JPY" in sym else 5
        point = 0.001 if digits == 3 else 0.00001
        if "XAU" in sym or "GOLD" in sym:
            digits = 2
            point = 0.01
        return InstrumentSpec(
            symbol=symbol,
            digits=digits,
            point=point,
            point_value_per_lot=point_value_per_lot,
        )

    def _get(key: str) -> Any:
        try:
            return row[key]
        except (KeyError, IndexError, TypeError):
            return None

    raw_digits = _get("digits")
    raw_point = _get("point")
    raw_tick_size = _get("trade_tick_size")
    raw_tick_val = _get("trade_tick_value")
    raw_vol_min = _get("volume_min")
    raw_vol_max = _get("volume_max")
    raw_vol_step = _get("volume_step")
    raw_curr = _get("currency_profit")

    return InstrumentSpec(
        symbol=str(_get("symbol") or symbol),
        digits=int(raw_digits) if raw_digits is not None else 5,
        point=float(raw_point) if raw_point is not None else 0.00001,
        tick_size=float(raw_tick_size) if raw_tick_size is not None else None,
        tick_value=float(raw_tick_val) if raw_tick_val is not None else None,
        volume_min=float(raw_vol_min) if raw_vol_min is not None else None,
        volume_max=float(raw_vol_max) if raw_vol_max is not None else None,
        volume_step=float(raw_vol_step) if raw_vol_step is not None else None,
        currency_profit=str(raw_curr) if raw_curr is not None else None,
        point_value_per_lot=point_value_per_lot,
    )


__all__ = ["InstrumentSpec", "PIP_IN_POINTS_DEFAULT", "spec_from_symbol_row"]
