"""Tests for Phase 5 Risk Assessment & Manual Decision Support Calculator."""

from __future__ import annotations

import pytest

from app.backtest.pnl import InstrumentSpec
from app.services.risk_calculator import RiskAssessment, compute_risk_assessment
from app.signals.models import DIRECTION_LONG, DIRECTION_SHORT, RiskPlan


@pytest.fixture
def eurusd_spec() -> InstrumentSpec:
    return InstrumentSpec(
        symbol="EURUSD",
        digits=5,
        point=0.00001,
        tick_size=0.00001,
        tick_value=1.0,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        currency_profit="USD",
    )


@pytest.fixture
def usdjpy_spec() -> InstrumentSpec:
    return InstrumentSpec(
        symbol="USDJPY",
        digits=3,
        point=0.001,
        tick_size=0.001,
        tick_value=0.67,  # Account is USD, profit is JPY -> ~$0.67 per tick
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        currency_profit="JPY",
    )


def test_risk_assessment_long_eurusd(eurusd_spec: InstrumentSpec) -> None:
    plan = RiskPlan(
        direction=DIRECTION_LONG,
        reference_entry=1.10000,
        stop_loss=1.09800,   # 200 points = 20.0 pips
        take_profit=1.10400,  # 400 points = 40.0 pips
        risk=0.00200,
        reward=0.00400,
        risk_reward=2.0,
        atr=0.00150,
        stop_distance_atr=1.33,
        room_r=2.5,
        valid=True,
    )

    # 1. Fixed lot sizing (0.10 lots)
    ra = compute_risk_assessment(
        plan,
        eurusd_spec,
        lots=0.10,
        account_balance=10000.0,
        spread_points=0.00015,  # 15 points
    )

    assert ra.symbol == "EURUSD"
    assert ra.direction == DIRECTION_LONG
    assert ra.reference_entry == 1.10000
    assert ra.stop_loss == 1.09800
    assert ra.take_profit == 1.10400
    assert ra.risk_reward == 2.0
    assert ra.stop_distance_pips == 20.0
    assert ra.target_distance_pips == 40.0
    assert ra.effective_lots == 0.10

    # Monetary risk on 0.10 lots = (0.00200 / 0.00001) * 1.0 * 0.10 = 200 * 0.10 = $20.00
    assert ra.monetary_risk == 20.00
    # Monetary reward on 0.10 lots = 400 * 0.10 = $40.00
    assert ra.monetary_reward == 40.00
    assert ra.account_currency == "USD"
    assert ra.risk_percent_of_balance == 0.20  # $20 / $10,000 = 0.20%
    assert ra.spread_points == 0.00015
    assert ra.spread_cost_estimate == 1.50
    assert "INFORMATIONAL ONLY" in ra.disclaimer


def test_risk_assessment_risk_amount_sizing(eurusd_spec: InstrumentSpec) -> None:
    plan = RiskPlan(
        direction=DIRECTION_LONG,
        reference_entry=1.10000,
        stop_loss=1.09800,  # 200 points ($200 per 1.0 lot)
        take_profit=1.10300,
        risk=0.00200,
        reward=0.00300,
        risk_reward=1.5,
        atr=0.00150,
        stop_distance_atr=1.33,
        room_r=2.0,
        valid=True,
    )

    # User wants to risk exactly $100
    ra = compute_risk_assessment(plan, eurusd_spec, risk_amount=100.0)
    # $100 / $200 per lot = 0.50 lots
    assert ra.effective_lots == 0.50
    assert ra.monetary_risk == 100.00


def test_risk_assessment_target_risk_pct(eurusd_spec: InstrumentSpec) -> None:
    plan = RiskPlan(
        direction=DIRECTION_SHORT,
        reference_entry=1.10000,
        stop_loss=1.10250,  # 250 points ($250 per lot)
        take_profit=1.09500,
        risk=0.00250,
        reward=0.00500,
        risk_reward=2.0,
        atr=0.00150,
        stop_distance_atr=1.66,
        room_r=2.5,
        valid=True,
    )

    # 1% risk on $5,000 balance = $50 target risk
    # Lots = $50 / $250 = 0.20 lots
    ra = compute_risk_assessment(
        plan, eurusd_spec, account_balance=5000.0, risk_pct=1.0
    )
    assert ra.effective_lots == 0.20
    assert ra.monetary_risk == 50.00
    assert ra.risk_percent_of_balance == 1.0


def test_risk_assessment_volume_clamping(eurusd_spec: InstrumentSpec) -> None:
    plan = RiskPlan(
        direction=DIRECTION_LONG,
        reference_entry=1.10000,
        stop_loss=1.09900,  # 100 points ($100 per lot)
        take_profit=1.10200,
        risk=0.00100,
        reward=0.00200,
        risk_reward=2.0,
        atr=0.00100,
        stop_distance_atr=1.0,
        room_r=2.0,
        valid=True,
    )

    # Target risk $0.50 -> raw lots = 0.005, which is below broker min 0.01
    ra = compute_risk_assessment(plan, eurusd_spec, risk_amount=0.50)
    assert ra.effective_lots == 0.01
    assert any("below broker minimum" in w for w in ra.warnings)


def test_risk_assessment_wide_spread_warning(eurusd_spec: InstrumentSpec) -> None:
    plan = RiskPlan(
        direction=DIRECTION_LONG,
        reference_entry=1.10000,
        stop_loss=1.09950,  # 50 points stop
        take_profit=1.10100,
        risk=0.00050,
        reward=0.00100,
        risk_reward=2.0,
        atr=0.00050,
        stop_distance_atr=1.0,
        room_r=2.0,
        valid=True,
    )

    # Spread is 15 points = 30% of stop distance (> 15% threshold)
    ra = compute_risk_assessment(plan, eurusd_spec, spread_points=0.00015)
    assert any("WIDE SPREAD WARNING" in w for w in ra.warnings)


def test_risk_assessment_jpy_pips(usdjpy_spec: InstrumentSpec) -> None:
    plan = RiskPlan(
        direction=DIRECTION_LONG,
        reference_entry=150.000,
        stop_loss=149.500,  # 500 points = 50.0 pips (pip_factor 100 for 3 digits)
        take_profit=151.000,
        risk=0.500,
        reward=1.000,
        risk_reward=2.0,
        atr=0.300,
        stop_distance_atr=1.66,
        room_r=2.0,
        valid=True,
    )

    ra = compute_risk_assessment(plan, usdjpy_spec, lots=0.10)
    assert ra.stop_distance_pips == 50.0
    assert ra.target_distance_pips == 100.0
    assert ra.account_currency == "JPY"
