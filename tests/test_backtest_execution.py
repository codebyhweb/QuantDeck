"""Hand-calculated trade-outcome tests (requirements 22, 24, 69, 70, 74, 75, 76).

Every number here is worked out by hand first and asserted second. The fixture
instrument is deliberately trivial - ``point = tick_size = tick_value = 1`` with
one lot - so **one price unit is exactly one currency unit** and each assertion
can be checked by reading it.

If these pass, the simulator's arithmetic is right. Nothing else in Phase 3 can be
trusted until they do.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.backtest.execution import (
    EntryPlan,
    PositionMonitor,
    entry_fill_price,
    simulate_position,
)
from app.backtest.models import CandleBar, ExitReason, TradeResult, TradeState
from app.backtest.pnl import InstrumentSpec
from app.backtest.settings import (
    SPREAD_MODEL_CANDLE,
    SPREAD_MODEL_NONE,
    BacktestSettings,
)
from app.signals.models import DIRECTION_LONG, DIRECTION_SHORT

START = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)


def bar(
    index: int,
    *,
    open_: float,
    high: float,
    low: float,
    close: float,
    spread: float = 0.0,
) -> CandleBar:
    return CandleBar(
        timestamp=START + timedelta(minutes=15 * index),
        open=open_,
        high=high,
        low=low,
        close=close,
        spread=spread,
    )


#: One price unit == one currency unit per lot, so the arithmetic is visible.
SPEC = InstrumentSpec(
    symbol="TEST",
    digits=2,
    point=1.0,
    tick_size=1.0,
    tick_value=1.0,
)

#: No spread and no slippage: the baseline case, so the raw outcome rules are
#: isolated from the cost model.
FREE = BacktestSettings(
    initial_balance=1000.0,
    lot_size=1.0,
    commission_per_lot=0.0,
    slippage_points=0.0,
    spread_model=SPREAD_MODEL_NONE,
)


def long_plan(entry: float = 100.0, stop: float = 95.0, target: float = 110.0) -> EntryPlan:
    """Entry 100, stop 95, target 110 - requirement 74's example, and a 2R trade."""
    return EntryPlan(
        direction=DIRECTION_LONG,
        reference_entry=entry,
        stop_loss=stop,
        take_profit=target,
        risk_distance=entry - stop,
        reward_distance=target - entry,
        risk_reward=2.0,
        signal_score=80,
    )


def short_plan(entry: float = 100.0, stop: float = 105.0, target: float = 90.0) -> EntryPlan:
    """Entry 100, stop 105, target 90 - requirement 75's example."""
    return EntryPlan(
        direction=DIRECTION_SHORT,
        reference_entry=entry,
        stop_loss=stop,
        take_profit=target,
        risk_distance=stop - entry,
        reward_distance=entry - target,
        risk_reward=2.0,
        signal_score=80,
    )


def simulate(plan: EntryPlan, bars: list[CandleBar], settings: BacktestSettings = FREE):
    return simulate_position(
        plan,
        bars,
        spec=SPEC,
        settings=settings,
        lots=settings.lot_size,
        spread_points=0.0,
        entry_timestamp=START,
    )


# ---------------------------------------------------------------------------
# Requirement 74: the three mandated long cases
# ---------------------------------------------------------------------------
class TestLongOutcomes:
    def test_target_reached_first(self) -> None:
        # Bar reaches 112 high, 99 low. Target 110 is inside the range, stop 95 is not.
        outcome = simulate(long_plan(), [bar(1, open_=100, high=112, low=99, close=111)])

        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.TP_HIT
        assert outcome.exit.state == TradeState.TP_HIT
        assert outcome.exit.price == 110.0
        assert outcome.exit.gapped is False
        assert outcome.result == TradeResult.WIN
        # Entry 100 -> exit 110 is +10 on one lot.
        assert outcome.gross_pnl == 10.0
        assert outcome.net_pnl == 10.0
        # Risk was 5, so +10 is exactly 2R.
        assert outcome.r_multiple == 2.0

    def test_stop_hit(self) -> None:
        # High 102 does not reach the target; low 94 passes the stop.
        outcome = simulate(long_plan(), [bar(1, open_=100, high=102, low=94, close=95)])

        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.SL_HIT
        assert outcome.exit.price == 95.0
        assert outcome.result == TradeResult.LOSS
        assert outcome.gross_pnl == -5.0
        assert outcome.r_multiple == -1.0

    def test_both_touched_within_one_candle_is_a_stop_loss(self) -> None:
        # High 111 passes the target AND low 94 passes the stop. OHLC cannot say
        # which came first, so requirement 22 makes this a stop loss.
        outcome = simulate(long_plan(), [bar(1, open_=100, high=111, low=94, close=100)])

        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.SL_HIT
        assert outcome.exit.price == 95.0
        assert outcome.result == TradeResult.LOSS
        assert outcome.net_pnl == -5.0

    def test_the_conservative_rule_never_prefers_the_winner(self) -> None:
        # Same shape, but 0.01 away from touching the target: still a stop loss.
        outcome = simulate(long_plan(), [bar(1, open_=100, high=109.99, low=95.0, close=100)])
        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.SL_HIT

    def test_touching_the_stop_exactly_counts_as_hit(self) -> None:
        outcome = simulate(long_plan(), [bar(1, open_=100, high=101, low=95.0, close=99)])
        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.SL_HIT

    def test_a_bar_that_touches_neither_level_leaves_the_trade_open(self) -> None:
        outcome = simulate(long_plan(), [bar(1, open_=100, high=104, low=97, close=102)])
        assert outcome.exit is None
        assert outcome.result == TradeResult.OPEN_AT_END

    def test_the_second_bar_can_close_it(self) -> None:
        outcome = simulate(
            long_plan(),
            [
                bar(1, open_=100, high=104, low=97, close=102),
                bar(2, open_=102, high=111, low=101, close=110),
            ],
        )
        assert outcome.exit is not None
        assert outcome.exit.timestamp == START + timedelta(minutes=30)
        assert outcome.exit.reason == ExitReason.TP_HIT
        assert outcome.bars_held == 2


# ---------------------------------------------------------------------------
# Requirement 75: the two mandated short cases
# ---------------------------------------------------------------------------
class TestShortOutcomes:
    def test_target_reached_first(self) -> None:
        # Low 88 passes target 90; high 103 does not reach stop 105.
        outcome = simulate(short_plan(), [bar(1, open_=100, high=103, low=88, close=90)])

        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.TP_HIT
        assert outcome.exit.price == 90.0
        assert outcome.result == TradeResult.WIN
        assert outcome.gross_pnl == 10.0
        assert outcome.r_multiple == 2.0

    def test_stop_hit(self) -> None:
        outcome = simulate(short_plan(), [bar(1, open_=100, high=106, low=98, close=105)])

        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.SL_HIT
        assert outcome.exit.price == 105.0
        assert outcome.gross_pnl == -5.0
        assert outcome.r_multiple == -1.0

    def test_both_touched_within_one_candle_is_a_stop_loss(self) -> None:
        outcome = simulate(short_plan(), [bar(1, open_=100, high=106, low=89, close=100)])

        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.SL_HIT
        assert outcome.exit.price == 105.0
        assert outcome.net_pnl == -5.0


# ---------------------------------------------------------------------------
# Requirements 69, 70: gaps through a level
# ---------------------------------------------------------------------------
class TestGapExecution:
    def test_a_long_gapping_through_its_stop_fills_at_the_open_not_the_stop(self) -> None:
        # The bar opens at 92, already below the 95 stop: the fill is 92, and the
        # loss is 8 rather than the 5 the stop implies.
        outcome = simulate(long_plan(), [bar(1, open_=92, high=93, low=91, close=92.5)])

        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.SL_HIT
        assert outcome.exit.gapped is True
        assert outcome.exit.price == 92.0
        assert outcome.gross_pnl == -8.0
        assert outcome.r_multiple == pytest.approx(-1.6)

    def test_a_short_gapping_through_its_stop_fills_at_the_open(self) -> None:
        # Opens at 108, above the 105 stop.
        outcome = simulate(short_plan(), [bar(1, open_=108, high=109, low=107, close=107.5)])

        assert outcome.exit is not None
        assert outcome.exit.gapped is True
        assert outcome.exit.price == 108.0
        assert outcome.gross_pnl == -8.0

    def test_a_long_gapping_above_its_target_is_reported_as_gapped(self) -> None:
        # A favourable gap is real, and is flagged so it is never mistaken for a
        # normal fill. It is not the assumed outcome anywhere.
        outcome = simulate(long_plan(), [bar(1, open_=113, high=114, low=112, close=113)])

        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.TP_HIT
        assert outcome.exit.gapped is True
        assert outcome.exit.price == 113.0
        assert outcome.gross_pnl == 13.0

    def test_the_gap_check_precedes_the_range_check(self) -> None:
        # If the gap were ignored and only the range examined, this bar would look
        # like "touched both" and fill at 95. It must fill at the open, 90.
        outcome = simulate(long_plan(), [bar(1, open_=90, high=111, low=89, close=110)])

        assert outcome.exit is not None
        assert outcome.exit.price == 90.0
        assert outcome.gross_pnl == -10.0


# ---------------------------------------------------------------------------
# Requirement 24: the signal candle's own movement is never used
# ---------------------------------------------------------------------------
class TestSignalCandleIsNeverUsed:
    def test_a_fresh_monitor_has_seen_no_bars(self) -> None:
        # The signal candle may have had a high of 130 and a low of 50 - both
        # levels. It is never passed to the monitor, so the trade is untouched.
        monitor = PositionMonitor(
            long_plan(),
            spec=SPEC,
            settings=FREE,
            lots=1.0,
            entry_price=100.0,
            entry_timestamp=START,
            spread_price=0.0,
        )
        assert monitor.is_open
        assert monitor.bars_held == 0

        # Only the following, quiet bar is fed in.
        monitor.advance(bar(1, open_=100, high=104, low=97, close=102))
        assert monitor.is_open
        assert monitor.bars_held == 1


# ---------------------------------------------------------------------------
# Requirement 76: PnL, commission, slippage and R by hand
# ---------------------------------------------------------------------------
class TestHandCalculatedCosts:
    def test_commission_and_slippage_are_subtracted_exactly_once_each(self) -> None:
        settings = BacktestSettings(
            initial_balance=1000.0,
            lot_size=0.5,
            commission_per_lot=2.0,
            slippage_points=1.0,
            spread_model=SPREAD_MODEL_NONE,
        )
        # Long with one point of slippage - one price unit adverse - so 101 not 100.
        plan = long_plan()
        entry_price, spread_price = entry_fill_price(
            plan, spec=SPEC, settings=settings, spread_points=0.0
        )
        assert entry_price == 101.0
        assert spread_price == 0.0

        outcome = simulate_position(
            plan,
            [bar(1, open_=101, high=112, low=100, close=111)],
            spec=SPEC,
            settings=settings,
            lots=0.5,
            spread_points=0.0,
            entry_timestamp=START,
        )

        # Exit at the target 110 from an entry of 101 is +9 price units.
        assert outcome.exit is not None and outcome.exit.price == 110.0
        # On 0.5 lots one price unit is 0.5 currency units: 9 x 0.5 = 4.5 gross.
        assert outcome.gross_pnl == pytest.approx(4.5)
        # Commission is 2.0 per lot on 0.5 lots = 1.0.
        assert outcome.commission == pytest.approx(1.0)
        # Net = 4.5 - 1.0. Slippage is already inside the entry price, so it is
        # reported but never subtracted a second time.
        assert outcome.net_pnl == pytest.approx(3.5)
        assert outcome.slippage_cost == pytest.approx(0.5)
        # Risk was 5 price units on 0.5 lots = 2.5 currency units.
        assert outcome.risk_money == pytest.approx(2.5)
        assert outcome.r_multiple == pytest.approx(3.5 / 2.5)

    def test_the_spread_is_charged_once_on_entry_against_the_position(self) -> None:
        settings = BacktestSettings(
            initial_balance=1000.0,
            lot_size=1.0,
            commission_per_lot=0.0,
            slippage_points=0.0,
            spread_model=SPREAD_MODEL_CANDLE,
        )
        # A 2-point spread on a 1-unit point: a long pays 100 + 2 = 102.
        entry_price, spread_price = entry_fill_price(
            long_plan(), spec=SPEC, settings=settings, spread_points=2.0
        )
        assert entry_price == 102.0
        assert spread_price == 2.0

        # A short receives the bid, so it sells 2 lower.
        short_entry, _ = entry_fill_price(
            short_plan(), spec=SPEC, settings=settings, spread_points=2.0
        )
        assert short_entry == 98.0

    def test_the_spread_costs_money_and_is_reported_not_double_counted(self) -> None:
        settings = BacktestSettings(
            initial_balance=1000.0,
            lot_size=1.0,
            commission_per_lot=0.0,
            slippage_points=0.0,
            spread_model=SPREAD_MODEL_CANDLE,
        )
        outcome = simulate_position(
            long_plan(),
            [bar(1, open_=102, high=112, low=101, close=111, spread=2.0)],
            spec=SPEC,
            settings=settings,
            lots=1.0,
            spread_points=2.0,
            entry_timestamp=START,
        )

        # Entry 102, exit 110: +8 rather than the +10 an idealised fill would show.
        assert outcome.exit is not None and outcome.exit.price == 110.0
        assert outcome.gross_pnl == pytest.approx(8.0)
        assert outcome.spread_cost == pytest.approx(2.0)
        assert outcome.net_pnl == pytest.approx(8.0)

    def test_a_breakeven_trade_is_neither_a_win_nor_a_loss(self) -> None:
        # Long with the target sitting exactly on the entry: an exit at 100 is flat.
        plan = EntryPlan(
            direction=DIRECTION_LONG,
            reference_entry=100.0,
            stop_loss=95.0,
            take_profit=100.0,
            risk_distance=5.0,
            reward_distance=0.0,
            risk_reward=0.0,
            signal_score=80,
        )
        outcome = simulate_position(
            plan,
            [bar(1, open_=100, high=101, low=99, close=100)],
            spec=SPEC,
            settings=FREE,
            lots=1.0,
            spread_points=0.0,
            entry_timestamp=START,
        )
        assert outcome.net_pnl == 0.0
        assert outcome.result == TradeResult.BREAKEVEN
        assert outcome.r_multiple == 0.0


# ---------------------------------------------------------------------------
# Plan validation: a plan that cannot be simulated must be refused
# ---------------------------------------------------------------------------
class TestPlanValidation:
    @pytest.mark.parametrize(
        "plan",
        [
            # Risk distance of zero would divide by zero in the R multiple.
            EntryPlan(DIRECTION_LONG, 100.0, 100.0, 110.0, 0.0, 10.0, 0.0, 80),
            # Stop above the entry is not a long.
            EntryPlan(DIRECTION_LONG, 100.0, 101.0, 110.0, -1.0, 10.0, 0.0, 80),
            # Target below the entry.
            EntryPlan(DIRECTION_LONG, 100.0, 95.0, 99.0, 5.0, -1.0, 0.0, 80),
            # A short whose target sits above the entry.
            EntryPlan(DIRECTION_SHORT, 100.0, 105.0, 101.0, 5.0, -1.0, 0.0, 80),
        ],
    )
    def test_an_inconsistent_plan_is_rejected_with_a_reason(self, plan: EntryPlan) -> None:
        reason = plan.validate()
        assert reason is not None and reason

    @pytest.mark.parametrize("plan", [long_plan(), short_plan()])
    def test_a_well_formed_plan_passes(self, plan: EntryPlan) -> None:
        assert plan.validate() is None


# ---------------------------------------------------------------------------
# MAX_TRADE_BARS: a configured exit is not a market outcome
# ---------------------------------------------------------------------------
class TestExpiry:
    def test_the_position_is_force_closed_at_the_configured_bar_count(self) -> None:
        settings = BacktestSettings(
            initial_balance=1000.0,
            lot_size=1.0,
            commission_per_lot=0.0,
            slippage_points=0.0,
            spread_model=SPREAD_MODEL_NONE,
            max_trade_bars=2,
        )
        outcome = simulate(
            long_plan(),
            [
                bar(1, open_=100, high=104, low=97, close=102),
                bar(2, open_=102, high=104, low=98, close=103),
                bar(3, open_=103, high=120, low=102, close=119),
            ],
            settings,
        )

        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.EXPIRED
        assert outcome.exit.price == 103.0
        assert outcome.bars_held == 2
        assert outcome.exit.state == TradeState.EXPIRED

    def test_zero_disables_the_rule(self) -> None:
        outcome = simulate(
            long_plan(),
            [
                bar(1, open_=100, high=104, low=97, close=102),
                bar(2, open_=102, high=104, low=98, close=103),
                bar(3, open_=103, high=120, low=102, close=119),
            ],
        )
        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.TP_HIT


# ---------------------------------------------------------------------------
# Swap is only charged when configured, and never invented
# ---------------------------------------------------------------------------
class TestSwap:
    def test_swap_is_zero_by_default_and_the_report_still_discloses_it(self) -> None:
        outcome = simulate(long_plan(), [bar(1, open_=100, high=112, low=99, close=111)])
        assert outcome.swap == 0.0
        disclosures = "\n".join(FREE.cost_disclosures())
        assert "Swap/financing was NOT modelled" in disclosures

    def test_a_configured_swap_is_charged_per_night_held(self) -> None:
        settings = BacktestSettings(
            initial_balance=1000.0,
            lot_size=1.0,
            commission_per_lot=0.0,
            slippage_points=0.0,
            spread_model=SPREAD_MODEL_NONE,
            swap_per_lot_per_night=3.0,
        )
        # Entered on day 0 and closed a day later: one date change.
        outcome = simulate_position(
            long_plan(),
            [CandleBar(START + timedelta(days=1), 100, 112, 99, 111)],
            spec=SPEC,
            settings=settings,
            lots=1.0,
            spread_points=0.0,
            entry_timestamp=START,
        )
        assert outcome.swap == pytest.approx(3.0)
        assert outcome.net_pnl == pytest.approx(10.0 - 3.0)
