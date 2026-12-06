"""Backtest configuration.

Every number that changes a result is configuration, not a constant buried in the
engine, so a run can state exactly what it assumed. The defaults are a *baseline*
configuration for study, not the user's account: ``INITIAL_BALANCE=1000`` and
``LOT_SIZE=0.01`` are chosen so the arithmetic is easy to follow, and the report
says so.

Costs are deliberately **explicit and adverse**:

* ``COMMISSION_PER_LOT`` is charged per trade (a round turn) and subtracted from
  net PnL. The default is 0 because the demo account charges nothing, and the
  report states that a real account might.
* ``SLIPPAGE_POINTS`` is applied to the *entry* in the adverse direction only.
  The default is 0 so the baseline isolates the strategy, and the report states
  that real fills slip.
* ``SPREAD_MODEL`` decides whether the broker's historical spread - which Phase 1
  already stores on every candle - is charged. See :class:`SpreadModel`.
* ``SWAP_PER_LOT_PER_NIGHT`` exists so a longer-holding study can include it; the
  default is 0 and the report says swap was not modelled.

None of these may be *silently* neutral: :meth:`BacktestSettings.cost_disclosures`
returns the list of things a reader must know to interpret a result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from app.errors import ConfigError

#: Charge the spread stored on the entry candle. This is real historical broker
#: data, not an estimate, so it is the default whenever the column is populated.
SPREAD_MODEL_CANDLE = "candle"
#: Charge no spread, and say so loudly. Only for isolating the strategy's raw
#: behaviour; it is never a realistic fill assumption.
SPREAD_MODEL_NONE = "none"
SPREAD_MODELS: tuple[str, ...] = (SPREAD_MODEL_CANDLE, SPREAD_MODEL_NONE)

DEFAULT_INITIAL_BALANCE = 1000.0
DEFAULT_LOT_SIZE = 0.01
DEFAULT_COMMISSION_PER_LOT = 0.0
DEFAULT_SLIPPAGE_POINTS = 0.0
DEFAULT_SPREAD_MODEL = SPREAD_MODEL_CANDLE
DEFAULT_SWAP_PER_LOT_PER_NIGHT = 0.0
DEFAULT_MAX_OPEN_TRADES = 1
DEFAULT_MAX_TRADE_BARS = 0
DEFAULT_POINT_VALUE_PER_LOT = 1.0


def _clean(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _to_float(key: str, raw: Any, *, default: float) -> float:
    text = _clean(raw)
    if text is None:
        return default
    try:
        return float(text)
    except (TypeError, ValueError):
        raise ConfigError(f"{key} must be a number, got {text!r}") from None


def _to_int(key: str, raw: Any, *, default: int, minimum: int | None = None) -> int:
    text = _clean(raw)
    if text is None:
        return default
    try:
        value = int(text)
    except (TypeError, ValueError):
        raise ConfigError(f"{key} must be a whole number, got {text!r}") from None
    if minimum is not None and value < minimum:
        raise ConfigError(f"{key} must be at least {minimum}, got {value}.")
    return value


_TRUE_VALUES = frozenset({"1", "true", "yes", "on", "y", "t"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off", "n", "f"})


def _to_bool(key: str, raw: Any, *, default: bool) -> bool:
    text = _clean(raw)
    if text is None:
        return default
    lowered = text.lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    raise ConfigError(f"{key} must be a boolean such as true/false, got {text!r}")


@dataclass(frozen=True, slots=True)
class BacktestSettings:
    """Everything the backtester needs beyond the strategy configuration.

    The strategy's own settings (periods, thresholds, score weights) are *not*
    duplicated here. Phase 3 reuses Phase 2's :class:`~app.signals.settings.
    StrategySettings` verbatim, because changing them would change the strategy
    and the entire point of the baseline is to measure the strategy as it is.
    """

    #: Starting account balance in the account currency.
    initial_balance: float = DEFAULT_INITIAL_BALANCE
    #: Fixed position size. Risk-based sizing is deliberately out of scope.
    lot_size: float = DEFAULT_LOT_SIZE
    #: Commission per lot charged once per trade.
    commission_per_lot: float = DEFAULT_COMMISSION_PER_LOT
    #: Adverse slippage on the entry fill, in points (broker-native units).
    slippage_points: float = DEFAULT_SLIPPAGE_POINTS
    #: See :class:`SpreadModel`.
    spread_model: str = DEFAULT_SPREAD_MODEL
    #: Swap per lot per night held. 0 means "not modelled".
    swap_per_lot_per_night: float = DEFAULT_SWAP_PER_LOT_PER_NIGHT
    #: Concurrent positions allowed per symbol. 1 is the Phase 3 baseline.
    max_open_trades: int = DEFAULT_MAX_OPEN_TRADES
    #: Force-exit a position after this many bars. 0 disables the rule.
    max_trade_bars: int = DEFAULT_MAX_TRADE_BARS
    #: PnL per point per lot, used only when the broker does not publish
    #: ``trade_tick_size`` / ``trade_tick_value`` for a symbol.
    point_value_per_lot: float = DEFAULT_POINT_VALUE_PER_LOT
    #: Refuse to run when the decision range contains a structurally invalid bar.
    block_on_invalid_candles: bool = True
    #: Treat every historical bar as final rather than consulting the live
    #: sync-audit trail. This is required for reproducibility: the live trail
    #: changes every time a sync runs, so using it would make the same backtest
    #: produce different results on different days. Dataset provenance is handled
    #: instead by the data-quality gate. See ``docs`` in README section 27.
    assume_final_bars: bool = True

    def __post_init__(self) -> None:
        if self.initial_balance <= 0:
            raise ConfigError(
                f"INITIAL_BALANCE must be greater than zero, got {self.initial_balance}."
            )
        if self.lot_size <= 0:
            raise ConfigError(f"LOT_SIZE must be greater than zero, got {self.lot_size}.")
        if self.commission_per_lot < 0:
            raise ConfigError(
                f"COMMISSION_PER_LOT cannot be negative, got {self.commission_per_lot}."
            )
        if self.slippage_points < 0:
            raise ConfigError(
                f"SLIPPAGE_POINTS cannot be negative, got {self.slippage_points}."
            )
        if self.spread_model not in SPREAD_MODELS:
            raise ConfigError(
                f"SPREAD_MODEL must be one of {', '.join(SPREAD_MODELS)}, "
                f"got {self.spread_model!r}."
            )
        if self.max_open_trades < 1:
            raise ConfigError(
                f"MAX_OPEN_TRADES must be at least 1, got {self.max_open_trades}. "
                "Use 1 for the baseline; overlapping positions are not modelled."
            )
        if self.max_trade_bars < 0:
            raise ConfigError(
                f"MAX_TRADE_BARS cannot be negative, got {self.max_trade_bars}."
            )
        if self.point_value_per_lot <= 0:
            raise ConfigError(
                f"POINT_VALUE_PER_LOT must be greater than zero, "
                f"got {self.point_value_per_lot}."
            )

    # -- disclosures -------------------------------------------------------
    def cost_disclosures(self) -> tuple[str, ...]:
        """What a reader must know to interpret a result from this settings set.

        A backtest that does not say what it assumed is not evidence, so these
        lines are printed with every report rather than being left implicit.
        """
        notes: list[str] = []
        if self.commission_per_lot == 0:
            notes.append(
                "Commission was NOT charged (COMMISSION_PER_LOT=0). A real account may "
                "charge per lot, and that cost is not in these numbers."
            )
        else:
            notes.append(
                f"Commission of {self.commission_per_lot:g} per lot was charged once "
                "per trade."
            )
        if self.slippage_points == 0:
            notes.append(
                "Entry slippage was NOT modelled (SLIPPAGE_POINTS=0). Every entry is "
                "assumed to fill at the reference price plus spread."
            )
        else:
            notes.append(
                f"Entry slippage of {self.slippage_points:g} point(s) was applied "
                "against the position."
            )
        if self.spread_model == SPREAD_MODEL_CANDLE:
            notes.append(
                "Spread was charged from the broker's own historical spread on each "
                "entry candle, which is real recorded data."
            )
        else:
            notes.append(
                "SPREAD MODEL UNAVAILABLE: no spread was charged because SPREAD_MODEL="
                "none was selected deliberately. These fills are optimistic."
            )
        notes.append(
            "Swap/financing was NOT modelled (SWAP_PER_LOT_PER_NIGHT=0)."
            if self.swap_per_lot_per_night == 0
            else f"Swap of {self.swap_per_lot_per_night:g} per lot per night was charged."
        )
        notes.append(
            f"Position size is a fixed {self.lot_size:g} lot(s) - no compounding, no "
            "risk-based sizing."
        )
        if self.max_open_trades == 1:
            notes.append(
                "At most one position per symbol: a signal arriving while a trade is "
                "open is recorded as skipped, not stacked."
            )
        return tuple(notes)

    # -- serialisation -----------------------------------------------------
    def to_mapping(self) -> dict[str, Any]:
        """Flat mapping used for the run hash and the stored run row."""
        return {
            "initial_balance": self.initial_balance,
            "lot_size": self.lot_size,
            "commission_per_lot": self.commission_per_lot,
            "slippage_points": self.slippage_points,
            "spread_model": self.spread_model,
            "swap_per_lot_per_night": self.swap_per_lot_per_night,
            "max_open_trades": self.max_open_trades,
            "max_trade_bars": self.max_trade_bars,
            "point_value_per_lot": self.point_value_per_lot,
            "assume_final_bars": self.assume_final_bars,
        }

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "BacktestSettings":
        """Build settings from environment-style values (strings or numbers)."""
        spread_model = (_clean(values.get("SPREAD_MODEL")) or DEFAULT_SPREAD_MODEL).lower()
        return cls(
            initial_balance=_to_float(
                "INITIAL_BALANCE",
                values.get("INITIAL_BALANCE"),
                default=DEFAULT_INITIAL_BALANCE,
            ),
            lot_size=_to_float("LOT_SIZE", values.get("LOT_SIZE"), default=DEFAULT_LOT_SIZE),
            commission_per_lot=_to_float(
                "COMMISSION_PER_LOT",
                values.get("COMMISSION_PER_LOT"),
                default=DEFAULT_COMMISSION_PER_LOT,
            ),
            slippage_points=_to_float(
                "SLIPPAGE_POINTS",
                values.get("SLIPPAGE_POINTS"),
                default=DEFAULT_SLIPPAGE_POINTS,
            ),
            spread_model=spread_model,
            swap_per_lot_per_night=_to_float(
                "SWAP_PER_LOT_PER_NIGHT",
                values.get("SWAP_PER_LOT_PER_NIGHT"),
                default=DEFAULT_SWAP_PER_LOT_PER_NIGHT,
            ),
            max_open_trades=_to_int(
                "MAX_OPEN_TRADES",
                values.get("MAX_OPEN_TRADES"),
                default=DEFAULT_MAX_OPEN_TRADES,
                minimum=1,
            ),
            max_trade_bars=_to_int(
                "MAX_TRADE_BARS",
                values.get("MAX_TRADE_BARS"),
                default=DEFAULT_MAX_TRADE_BARS,
                minimum=0,
            ),
            point_value_per_lot=_to_float(
                "POINT_VALUE_PER_LOT",
                values.get("POINT_VALUE_PER_LOT"),
                default=DEFAULT_POINT_VALUE_PER_LOT,
            ),
            block_on_invalid_candles=_to_bool(
                "BACKTEST_BLOCK_ON_INVALID_CANDLES",
                values.get("BACKTEST_BLOCK_ON_INVALID_CANDLES"),
                default=True,
            ),
            assume_final_bars=_to_bool(
                "BACKTEST_ASSUME_FINAL_BARS",
                values.get("BACKTEST_ASSUME_FINAL_BARS"),
                default=True,
            ),
        )


#: Every configuration key Phase 3 reads from the environment.
BACKTEST_ENV_KEYS: tuple[str, ...] = (
    "INITIAL_BALANCE",
    "LOT_SIZE",
    "COMMISSION_PER_LOT",
    "SLIPPAGE_POINTS",
    "SPREAD_MODEL",
    "SWAP_PER_LOT_PER_NIGHT",
    "MAX_OPEN_TRADES",
    "MAX_TRADE_BARS",
    "POINT_VALUE_PER_LOT",
    "BACKTEST_BLOCK_ON_INVALID_CANDLES",
    "BACKTEST_ASSUME_FINAL_BARS",
    "BACKTEST_START",
    "BACKTEST_END",
)


__all__ = [
    "BACKTEST_ENV_KEYS",
    "BacktestSettings",
    "DEFAULT_COMMISSION_PER_LOT",
    "DEFAULT_INITIAL_BALANCE",
    "DEFAULT_LOT_SIZE",
    "DEFAULT_MAX_OPEN_TRADES",
    "DEFAULT_MAX_TRADE_BARS",
    "DEFAULT_POINT_VALUE_PER_LOT",
    "DEFAULT_SLIPPAGE_POINTS",
    "DEFAULT_SPREAD_MODEL",
    "DEFAULT_SWAP_PER_LOT_PER_NIGHT",
    "SPREAD_MODEL_CANDLE",
    "SPREAD_MODEL_NONE",
    "SPREAD_MODELS",
]
