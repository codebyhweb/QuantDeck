"""Risk calculation: reference entry, stop loss, take profit.

Phase-2 requirements 25-28 and 30.

Method
------
* **Reference entry** is the close of the signal candle. It is stored and labelled
  as a *Signal Reference Entry*: the engine has no way to know what price the user
  will actually be filled at, and pretending otherwise would be dishonest. No
  slippage, commission or swap is modelled in Phase 2.
* **Stop loss** is ATR-based: ``entry -/+ ATR x atr_stop_multiplier``. ATR is used
  because it scales the stop with the instrument's own volatility, so the same
  multiplier means the same thing on EURUSD and XAUUSD. The multiplier comes from
  configuration and is never hardcoded.
* **Take profit** is derived from the risk: ``entry +/- risk x min_risk_reward``.
  With the default ``min_risk_reward = 2.0`` the target is 2R.

Why the level check is separate from the target
----------------------------------------------
Because the target is *defined* as ``risk x min_risk_reward``, a "does the plan
satisfy minimum R:R" test would always pass and would be worthless. What actually
makes a plan tradable is whether there is that much room before the market's own
structure: a 2R target with a confirmed resistance level 0.4R away is a plan to
hold through the level. So this module reports ``room_r`` - the distance to the
nearest opposing confirmed swing level, measured in R multiples - and the strategy
treats too little room as a veto (requirement 28).

Rounding
--------
Prices are rounded to 10 decimal places. That is far finer than any broker's
precision (5 for EURUSD, 2 for XAUUSD) so it cannot move a level meaningfully,
while removing binary floating-point noise such as ``1.0998199999999999``. The
stored risk/reward is then computed from the stored prices, so every saved signal
is internally consistent: recomputing R:R from its own row reproduces its R:R.
Display precision is a formatting concern and lives in the CLI.
"""

from __future__ import annotations

import math

from app.analysis.levels import LevelContext
from app.signals.models import (
    DIRECTION_LONG,
    DIRECTION_SHORT,
    RiskPlan,
)
from app.signals.settings import StrategySettings

#: Decimal places kept for derived prices (see the module docstring).
PRICE_PRECISION = 10

#: Decimal places kept for the stored risk/reward ratio.
RR_PRECISION = 6


def _round_price(value: float) -> float:
    return round(float(value), PRICE_PRECISION)


def build_risk_plan(
    *,
    direction: str,
    entry: float,
    atr: float | None,
    settings: StrategySettings,
    levels: LevelContext | None = None,
) -> RiskPlan:
    """Build the stop and target for one direction.

    Returns a plan with ``valid = False`` and a ``reason`` when it cannot be
    built (no usable ATR). Callers must treat an invalid plan as a veto - never
    as a zero-cost setup.
    """
    if direction not in (DIRECTION_LONG, DIRECTION_SHORT):
        raise ValueError(f"Unknown direction {direction!r}")

    # ``isfinite`` is not paranoia: ``nan <= 0`` is False and ``inf`` is > 0, so an
    # ATR of NaN or infinity would pass a naive ``atr <= 0`` guard and produce a
    # plan with NaN or infinite prices that still claimed ``valid = True``. Found
    # by the Phase-2 adversarial audit (an infinite ATR yielded stop_loss = -inf).
    if atr is None or not math.isfinite(atr) or atr <= 0:
        detail = "unavailable" if atr is None else repr(float(atr))
        return RiskPlan(
            direction=direction,
            reference_entry=_round_price(entry),
            stop_loss=float("nan"),
            take_profit=float("nan"),
            risk=0.0,
            reward=0.0,
            risk_reward=0.0,
            atr=0.0,
            stop_distance_atr=0.0,
            room_r=None,
            valid=False,
            reason=(
                f"ATR is {detail}, so a volatility-scaled stop cannot be placed. "
                "Without a usable ATR there is no defined risk, and the setup is refused."
            ),
        )

    if not math.isfinite(entry) or entry <= 0:
        return RiskPlan(
            direction=direction,
            reference_entry=float("nan"),
            stop_loss=float("nan"),
            take_profit=float("nan"),
            risk=0.0,
            reward=0.0,
            risk_reward=0.0,
            atr=atr,
            stop_distance_atr=0.0,
            room_r=None,
            valid=False,
            reason=f"reference entry {entry!r} is not a usable price",
        )

    stop_distance = atr * settings.atr_stop_multiplier
    reference_entry = _round_price(entry)

    if direction == DIRECTION_LONG:
        stop_loss = _round_price(reference_entry - stop_distance)
        risk = reference_entry - stop_loss
        take_profit = _round_price(reference_entry + risk * settings.min_risk_reward)
    else:
        stop_loss = _round_price(reference_entry + stop_distance)
        risk = stop_loss - reference_entry
        take_profit = _round_price(reference_entry - risk * settings.min_risk_reward)

    reward = abs(take_profit - reference_entry)
    risk_reward = round(reward / risk, RR_PRECISION) if risk > 0 else 0.0

    room_r = _room_in_r(direction, levels, risk)

    if risk <= 0:
        return RiskPlan(
            direction=direction,
            reference_entry=reference_entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk=risk,
            reward=reward,
            risk_reward=risk_reward,
            atr=atr,
            stop_distance_atr=settings.atr_stop_multiplier,
            room_r=room_r,
            valid=False,
            reason="stop distance collapsed to zero, so risk cannot be defined",
        )

    return RiskPlan(
        direction=direction,
        reference_entry=reference_entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        risk=round(risk, PRICE_PRECISION),
        reward=round(reward, PRICE_PRECISION),
        risk_reward=risk_reward,
        atr=atr,
        stop_distance_atr=settings.atr_stop_multiplier,
        room_r=room_r,
        valid=True,
    )


def _room_in_r(direction: str, levels: LevelContext | None, risk: float) -> float | None:
    """Distance to the nearest opposing level, in R multiples.

    ``None`` means there is no confirmed level in the way at all, which is not a
    failure - it means clear air.
    """
    if levels is None or not levels.available or risk <= 0:
        return None
    distance = (
        levels.distance_to_resistance if direction == DIRECTION_LONG else levels.distance_to_support
    )
    if distance is None:
        return None
    return round(distance / risk, 6)


def risk_reward_satisfied(plan: RiskPlan, settings: StrategySettings) -> bool:
    """Whether the plan meets the configured minimum R:R.

    A documented tolerance absorbs the last bits of binary floating point: the
    target is *constructed* to sit at exactly ``min_risk_reward``, and without a
    tolerance a value of ``1.9999999999998`` would veto a correct plan.
    """
    if not plan.valid:
        return False
    return plan.risk_reward + 1e-6 >= settings.min_risk_reward


def room_satisfied(plan: RiskPlan, settings: StrategySettings) -> bool:
    """Whether there is enough room before the nearest opposing level."""
    if not plan.valid:
        return False
    if plan.room_r is None:
        return True  # no confirmed level in the way
    return plan.room_r + 1e-9 >= settings.min_level_room_r


__all__ = [
    "PRICE_PRECISION",
    "RR_PRECISION",
    "build_risk_plan",
    "risk_reward_satisfied",
    "room_satisfied",
]
