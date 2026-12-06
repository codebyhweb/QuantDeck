"""Risk assessment and manual decision support calculator (Phase 5, Section 7).

QuantDeck is a signal and prediction tool, NOT an order-execution engine.
This module translates mathematical price distances (entry, stop-loss, take-profit)
into concrete risk figures (points, pips, monetary risk, recommended volume, spread cost)
for manual trader evaluation in MetaTrader 5.

All monetary calculations use the broker's real tick specifications recorded from MT5:
    monetary_risk = (price_delta / tick_size) * tick_value * lots
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from app.backtest.pnl import InstrumentSpec
from app.signals.models import DIRECTION_LONG, DIRECTION_SHORT, RiskPlan, SignalDecision


@dataclass(frozen=True, slots=True)
class RiskAssessment:
    """Detailed risk and position sizing assessment for manual execution."""

    symbol: str
    direction: str
    reference_entry: float
    stop_loss: float
    take_profit: float
    risk_reward: float

    # Distances
    stop_distance_points: float
    stop_distance_pips: float
    target_distance_points: float
    target_distance_pips: float

    # Position Volume
    effective_lots: float
    volume_min: float | None
    volume_max: float | None
    volume_step: float | None

    # Monetary Projections (in account currency)
    monetary_risk: float | None
    monetary_reward: float | None
    risk_percent_of_balance: float | None
    account_currency: str

    # Spread & Costs
    spread_points: float
    spread_cost_estimate: float | None
    spread_to_stop_ratio: float

    # Warnings & Advice
    warnings: tuple[str, ...]
    disclaimer: str = (
        "INFORMATIONAL ONLY: QuantDeck does NOT execute, modify, or manage live trades. "
        "Reference entry is not a guaranteed fill price. Slippage and live market spread "
        "may affect real execution. Verify all parameters in MetaTrader 5 before trading."
    )


def compute_risk_assessment(
    plan_or_decision: SignalDecision | RiskPlan,
    spec: InstrumentSpec,
    *,
    lots: float | None = None,
    risk_amount: float | None = None,
    account_balance: float | None = None,
    risk_pct: float | None = None,
    spread_points: float = 0.0,
    account_currency: str = "USD",
) -> RiskAssessment:
    """Compute comprehensive risk figures for a Phase 2 SignalDecision or RiskPlan."""
    if isinstance(plan_or_decision, RiskPlan):
        plan = plan_or_decision
        symbol = spec.symbol
    else:
        plan = plan_or_decision.plan
        symbol = plan_or_decision.symbol

    if plan is None:
        raise ValueError(f"Signal decision for {symbol} does not have a risk plan.")

    direction = plan.direction
    entry = plan.reference_entry
    sl = plan.stop_loss
    tp = plan.take_profit

    # Distances in price points
    stop_dist = abs(entry - sl)
    target_dist = abs(entry - tp)
    rr = target_dist / stop_dist if stop_dist > 1e-9 else 0.0

    # Distances in conventional display pips
    pip_size = spec.pip_size
    stop_pips = stop_dist / pip_size if pip_size > 0 else 0.0
    target_pips = target_dist / pip_size if pip_size > 0 else 0.0

    warnings: list[str] = []

    # Derive target risk amount if percentage of balance specified
    effective_target_risk = risk_amount
    if effective_target_risk is None and account_balance is not None and risk_pct is not None:
        if account_balance > 0 and risk_pct > 0:
            effective_target_risk = account_balance * (risk_pct / 100.0)

    # Derive lot size
    tick_size = spec.effective_tick_size
    tick_val = spec.effective_tick_value

    effective_lots: float = 0.01  # Default minimum lot
    if effective_target_risk is not None and effective_target_risk > 0:
        # Calculate loss per 1.0 lot: (stop_dist / tick_size) * tick_val
        risk_per_lot = (stop_dist / tick_size) * tick_val
        if risk_per_lot > 1e-9:
            raw_lots = effective_target_risk / risk_per_lot
            # Align to step
            step = spec.volume_step or 0.01
            aligned_lots = math.floor((raw_lots / step) + 1e-7) * step
            # Clamp to min/max
            v_min = spec.volume_min or 0.01
            v_max = spec.volume_max or 100.0
            effective_lots = max(v_min, min(v_max, round(aligned_lots, 4)))
            if aligned_lots < v_min:
                warnings.append(
                    f"Target risk (${effective_target_risk:.2f}) requires volume below broker minimum ({v_min} lots). Clamped to {v_min} lots."
                )
    elif lots is not None and lots > 0:
        effective_lots = float(lots)
    else:
        # Fallback to 0.01 lot
        effective_lots = spec.volume_min or 0.01

    # Check volume constraints
    if spec.volume_min and effective_lots < spec.volume_min:
        warnings.append(f"Volume {effective_lots} is below broker minimum ({spec.volume_min}).")
    if spec.volume_max and effective_lots > spec.volume_max:
        warnings.append(f"Volume {effective_lots} exceeds broker maximum ({spec.volume_max}).")

    # Compute monetary figures
    monetary_risk = (stop_dist / tick_size) * tick_val * effective_lots
    monetary_reward = (target_dist / tick_size) * tick_val * effective_lots

    risk_pct_balance = None
    if account_balance is not None and account_balance > 0:
        risk_pct_balance = (monetary_risk / account_balance) * 100.0
        if risk_pct_balance > 5.0:
            warnings.append(
                f"HIGH RISK WARNING: Monetary risk (${monetary_risk:.2f}) represents {risk_pct_balance:.1f}% of account balance."
            )

    # Spread metrics
    spread_cost = (spread_points / tick_size) * tick_val * effective_lots if spread_points > 0 else 0.0
    spread_to_stop = spread_points / stop_dist if stop_dist > 1e-9 else 0.0
    if spread_to_stop > 0.15:
        warnings.append(
            f"WIDE SPREAD WARNING: Spread ({spread_points:.5f}) represents {spread_to_stop*100:.1f}% of stop-loss distance."
        )

    return RiskAssessment(
        symbol=symbol,
        direction=direction,
        reference_entry=entry,
        stop_loss=sl,
        take_profit=tp,
        risk_reward=round(rr, 2),
        stop_distance_points=round(stop_dist, spec.digits),
        stop_distance_pips=round(stop_pips, 1),
        target_distance_points=round(target_dist, spec.digits),
        target_distance_pips=round(target_pips, 1),
        effective_lots=effective_lots,
        volume_min=spec.volume_min,
        volume_max=spec.volume_max,
        volume_step=spec.volume_step,
        monetary_risk=round(monetary_risk, 2),
        monetary_reward=round(monetary_reward, 2),
        risk_percent_of_balance=round(risk_pct_balance, 2) if risk_pct_balance is not None else None,
        account_currency=spec.currency_profit or account_currency,
        spread_points=spread_points,
        spread_cost_estimate=round(spread_cost, 2) if spread_cost > 0 else None,
        spread_to_stop_ratio=round(spread_to_stop, 4),
        warnings=tuple(warnings),
    )
