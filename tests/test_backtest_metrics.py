"""Hand-calculated metric tests (requirements 40 to 53, 77, 78, 79).

Requirement 77 supplies the equity sequence ``+10, -5, +20, -10``; requirement 78
supplies wins of ``+100, +200`` against losses of ``-50, -100`` for a profit factor
of ``2.0``; requirement 79 asks for expectancy against a manual calculation. All
three are asserted verbatim, plus the edge cases that make a metric honest: no
losing trades, no trades at all, and a position still open at the end.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.backtest.account import EquityTracker, maximum_drawdown_from
from app.backtest.metrics import (
    by_direction,
    by_score_band,
    by_session,
    by_symbol,
    closed_trades,
    compute_metrics,
    session_of,
)
from app.backtest.models import (
    ExitReason,
    SimulatedTrade,
    TradeResult,
    TradeState,
)
from app.signals.models import DIRECTION_LONG, DIRECTION_SHORT

START = datetime(2026, 1, 5, 8, 0, tzinfo=timezone.utc)


def trade(
    net_pnl: float,
    *,
    r: float | None = None,
    index: int = 0,
    result: TradeResult | None = None,
    direction: str = DIRECTION_LONG,
    symbol: str = "EURUSD",
    score: int = 80,
    hour: int = 8,
    entry: float = 100.0,
    risk: float = 5.0,
) -> SimulatedTrade:
    """A trade record with only the fields a metric actually reads."""
    entry_time = START.replace(hour=hour) + timedelta(minutes=15 * index)
    state = TradeState.TP_HIT if net_pnl > 0 else TradeState.SL_HIT
    return SimulatedTrade(
        symbol=symbol,
        timeframe="M15",
        strategy_name="TrendPullbackV1",
        strategy_version="1.0.0",
        signal_timestamp=entry_time,
        entry_timestamp=entry_time,
        exit_timestamp=entry_time + timedelta(minutes=30),
        direction=direction,
        state=state,
        result=result if result is not None else (TradeResult.WIN if net_pnl > 0 else TradeResult.LOSS),
        exit_reason=ExitReason.TP_HIT if net_pnl > 0 else ExitReason.SL_HIT,
        reference_entry=entry,
        entry_price=entry,
        stop_loss=entry - risk,
        take_profit=entry + 2 * risk,
        exit_price=entry + (net_pnl if direction == DIRECTION_LONG else -net_pnl),
        lot_size=0.01,
        risk_distance=risk,
        reward_distance=2 * risk,
        risk_reward=2.0,
        gross_pnl=net_pnl,
        commission=0.0,
        swap=0.0,
        slippage_cost=0.0,
        spread_cost=0.0,
        net_pnl=net_pnl,
        r_multiple=r if r is not None else net_pnl / risk,
        bars_held=2,
        duration_seconds=1800.0,
        signal_score=score,
    )


def outcome_of(trades: list[SimulatedTrade], initial: float = 1000.0):
    """Run the realised PnL through the account tracker, as the replay does."""
    tracker = EquityTracker(initial_balance=initial)
    for index, item in enumerate(trades):
        tracker.settle(item.net_pnl)
        tracker.mark(START + timedelta(minutes=15 * index))
    return compute_metrics(
        trades,
        initial_balance=initial,
        final_equity=tracker.final_equity,
        peak_equity=tracker.peak_equity,
        maximum_drawdown=tracker.maximum_drawdown,
        maximum_drawdown_percentage=tracker.maximum_drawdown_percentage,
    )


# ---------------------------------------------------------------------------
# Requirement 77: the equity curve, by hand
# ---------------------------------------------------------------------------
class TestEquityCurve:
    def test_the_mandated_sequence(self) -> None:
        # +10, -5, +20, -10 from 1000:
        #   1010 (peak 1010, dd 0)
        #   1005 (peak 1010, dd 5)
        #   1025 (peak 1025, dd 0)
        #   1015 (peak 1025, dd 10)   <- maximum
        drawdown, percentage = maximum_drawdown_from([10.0, -5.0, 20.0, -10.0], 1000.0)

        assert drawdown == pytest.approx(10.0)
        # 10 / 1025 = 0.9756%
        assert percentage == pytest.approx(10.0 / 1025.0 * 100.0)

    def test_balance_peak_and_drawdown_at_every_step(self) -> None:
        tracker = EquityTracker(initial_balance=1000.0)

        opening = tracker.mark(START)
        assert (opening.balance, opening.equity, opening.drawdown) == (1000.0, 1000.0, 0.0)

        tracker.settle(10.0)
        point = tracker.mark(START + timedelta(minutes=1))
        assert (point.balance, point.equity, point.drawdown) == (1010.0, 1010.0, 0.0)

        tracker.settle(-5.0)
        point = tracker.mark(START + timedelta(minutes=2))
        assert (point.balance, point.equity, point.drawdown) == (1005.0, 1005.0, 5.0)

        tracker.settle(20.0)
        point = tracker.mark(START + timedelta(minutes=3))
        assert (point.balance, point.equity, point.drawdown) == (1025.0, 1025.0, 0.0)

        tracker.settle(-10.0)
        point = tracker.mark(START + timedelta(minutes=4))
        assert (point.balance, point.equity, point.drawdown) == (1015.0, 1015.0, 10.0)
        assert tracker.peak_equity == 1025.0
        assert tracker.maximum_drawdown == 10.0
        assert len(tracker.points) == 5

    def test_an_unrealised_position_shows_up_in_equity_not_in_balance(self) -> None:
        tracker = EquityTracker(initial_balance=1000.0)
        point = tracker.mark(START, open_pnl=-40.0)

        assert point.balance == 1000.0, "an open position cannot change the balance"
        assert point.equity == 960.0
        assert point.drawdown == 40.0, "an open loss is a real drawdown"

    def test_drawdown_is_measured_from_the_peak_not_from_the_start(self) -> None:
        tracker = EquityTracker(initial_balance=1000.0)
        tracker.settle(200.0)
        tracker.mark(START)
        tracker.settle(-50.0)
        point = tracker.mark(START + timedelta(minutes=1))

        # Down 50 from a peak of 1200, not 50 from the 1000 it started at.
        assert point.drawdown == 50.0
        assert tracker.maximum_drawdown_percentage == pytest.approx(50.0 / 1200.0 * 100.0)


# ---------------------------------------------------------------------------
# Requirement 78: profit factor by hand
# ---------------------------------------------------------------------------
class TestProfitFactor:
    def test_the_mandated_ratio(self) -> None:
        trades = [trade(100.0), trade(200.0), trade(-50.0), trade(-100.0)]
        report = outcome_of(trades)

        assert report.gross_profit == pytest.approx(300.0)
        assert report.gross_loss == pytest.approx(150.0)
        # 300 / 150 = 2.0 exactly, as requirement 78 specifies.
        assert report.profit_factor == pytest.approx(2.0)

    def test_no_losing_trades_is_undefined_not_infinite(self) -> None:
        report = outcome_of([trade(100.0), trade(50.0)])

        assert report.profit_factor is None
        assert report.profit_factor_undefined is True
        assert report.gross_loss == 0.0

    def test_no_trades_reports_nothing_rather_than_zeroes(self) -> None:
        report = outcome_of([])

        assert report.total_trades == 0
        assert report.profit_factor is None
        assert report.win_rate is None
        assert report.expectancy is None
        assert report.net_profit == 0.0
        # An undefined ratio is not "no profit factor observed".
        assert report.profit_factor_undefined is False


# ---------------------------------------------------------------------------
# Requirement 79: expectancy by hand
# ---------------------------------------------------------------------------
class TestExpectancy:
    def test_the_mandated_calculation(self) -> None:
        # Two wins of +100 and +200 (average +150), two losses of -50 and -100
        # (average -75), four trades:
        #   (2/4 x 150) - (2/4 x 75) = 75 - 37.5 = 37.5
        report = outcome_of([trade(100.0), trade(200.0), trade(-50.0), trade(-100.0)])

        assert report.average_win == pytest.approx(150.0)
        assert report.average_loss == pytest.approx(75.0)
        assert report.expectancy == pytest.approx(37.5)
        # With no break-even trades this equals net profit over trade count.
        assert report.net_profit == pytest.approx(150.0)
        assert report.net_profit / report.total_trades == pytest.approx(37.5)

    def test_win_rate_alone_does_not_describe_a_strategy(self) -> None:
        # Requirement 44: 40% winners can be far better than 80% winners.
        few_big = outcome_of([trade(40.0, index=i) for i in range(2)] + [trade(-10.0, index=i + 2) for i in range(3)])
        many_small = outcome_of([trade(6.0, index=i) for i in range(8)] + [trade(-30.0, index=i + 8) for i in range(2)])

        assert many_small.win_rate > few_big.win_rate
        assert few_big.net_profit > many_small.net_profit, "the higher win rate loses more money"
        assert few_big.expectancy > many_small.expectancy

    def test_expectancy_in_r_is_the_average_r(self) -> None:
        trades = [trade(10.0, r=2.0), trade(-5.0, r=-1.0), trade(5.0, r=1.0)]
        report = outcome_of(trades)

        assert report.average_r == pytest.approx(2.0 / 3.0)
        assert report.expectancy_r == pytest.approx(2.0 / 3.0)
        assert report.median_r == pytest.approx(1.0)

    def test_zero_expectancy_is_reported_as_zero_not_as_missing(self) -> None:
        report = outcome_of([trade(10.0), trade(-10.0)])
        assert report.expectancy == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Requirement 46: streaks
# ---------------------------------------------------------------------------
class TestStreaks:
    def test_the_longest_run_of_each_kind(self) -> None:
        trades = [
            trade(10.0, index=0),   # W
            trade(10.0, index=1),   # W
            trade(-5.0, index=2),   # L
            trade(-5.0, index=3),   # L
            trade(-5.0, index=4),   # L
            trade(10.0, index=5),   # W
        ]
        report = outcome_of(trades)

        assert report.longest_winning_streak == 2
        assert report.longest_losing_streak == 3

    def test_a_scratch_breaks_a_streak(self) -> None:
        trades = [
            trade(10.0, index=0),
            trade(0.0, index=1, result=TradeResult.BREAKEVEN),
            trade(10.0, index=2),
        ]
        report = outcome_of(trades)

        # Two wins separated by a scratch is not a three-trade winning run.
        assert report.longest_winning_streak == 1
        assert report.break_even_trades == 1
        assert report.win_rate == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# Requirement 68: an open position is not a win or a loss
# ---------------------------------------------------------------------------
class TestOpenAtEnd:
    def test_it_is_excluded_from_every_closed_statistic(self) -> None:
        open_trade = trade(
            500.0, index=2, result=TradeResult.OPEN_AT_END, r=100.0
        )
        trades = [trade(10.0, index=0), trade(-5.0, index=1), open_trade]
        report = outcome_of(trades)

        assert report.total_trades == 2, "the open position is not a completed trade"
        assert report.winning_trades == 1
        assert report.losing_trades == 1
        # Its paper profit must not appear in any realised figure.
        assert report.net_profit == pytest.approx(5.0)
        assert report.gross_profit == pytest.approx(10.0)
        assert report.largest_win == pytest.approx(10.0)
        assert report.average_r == pytest.approx((2.0 + -1.0) / 2)

    def test_the_filter_is_explicit(self) -> None:
        trades = [trade(10.0), trade(-5.0, index=1), trade(99.0, index=2, result=TradeResult.OPEN_AT_END)]
        assert len(closed_trades(trades)) == 2


# ---------------------------------------------------------------------------
# Requirements 47 to 53: breakdowns
# ---------------------------------------------------------------------------
class TestBreakdowns:
    def test_by_direction_separates_longs_from_shorts(self) -> None:
        trades = [
            trade(10.0, index=0, direction=DIRECTION_LONG),
            trade(-5.0, index=1, direction=DIRECTION_LONG),
            trade(20.0, index=2, direction=DIRECTION_SHORT),
        ]
        rows = {row.label: row for row in by_direction(trades)}

        assert rows[DIRECTION_LONG].trades == 2
        assert rows[DIRECTION_LONG].net_pnl == pytest.approx(5.0)
        assert rows[DIRECTION_SHORT].trades == 1
        assert rows[DIRECTION_SHORT].win_rate == pytest.approx(1.0)
        # A short-only loss would be visible even if the longs were profitable.
        assert rows[DIRECTION_LONG].profit_factor == pytest.approx(2.0)

    def test_by_symbol_keeps_instruments_apart(self) -> None:
        trades = [
            trade(100.0, index=0, symbol="EURUSD"),
            trade(-40.0, index=1, symbol="USDJPY"),
            trade(-40.0, index=2, symbol="XAUUSD"),
        ]
        rows = {row.label: row for row in by_symbol(trades)}

        assert rows["EURUSD"].net_pnl == pytest.approx(100.0)
        assert rows["USDJPY"].net_pnl == pytest.approx(-40.0)
        assert rows["XAUUSD"].net_pnl == pytest.approx(-40.0)

    def test_by_score_band_uses_the_specified_ranges(self) -> None:
        trades = [
            trade(10.0, index=0, score=65),
            trade(10.0, index=1, score=75),
            trade(10.0, index=2, score=85),
            trade(10.0, index=3, score=95),
        ]
        labels = [row.label for row in by_score_band(trades)]

        assert labels == ["60-69", "70-79", "80-89", "90-100"]

    @pytest.mark.parametrize(
        ("hour", "expected"),
        [
            (0, "Asian"),
            (6, "Asian"),
            (7, "London"),
            (12, "London"),
            (13, "New York"),
            (20, "New York"),
            (21, "Off-hours"),
            (23, "Off-hours"),
        ],
    )
    def test_session_classification_is_documented_and_deterministic(
        self, hour: int, expected: str
    ) -> None:
        assert session_of(START.replace(hour=hour)) == expected

    def test_by_session_groups_entries(self) -> None:
        trades = [
            trade(10.0, index=0, hour=3),
            trade(-5.0, index=1, hour=9),
            trade(7.0, index=2, hour=15),
        ]
        labels = {row.label for row in by_session(trades)}
        assert labels == {"Asian", "London", "New York"}


# ---------------------------------------------------------------------------
# Account-level figures
# ---------------------------------------------------------------------------
class TestAccountFigures:
    def test_return_percentage_and_peak_are_from_the_curve(self) -> None:
        report = outcome_of([trade(100.0), trade(50.0)], initial=1000.0)

        assert report.initial_balance == 1000.0
        assert report.final_balance == pytest.approx(1150.0)
        assert report.return_percentage == pytest.approx(15.0)
        assert report.peak_equity == pytest.approx(1150.0)
        assert report.maximum_drawdown == 0.0

    def test_a_drawdown_sequence_is_carried_into_the_report(self) -> None:
        trades = [trade(50.0, index=0), trade(-80.0, index=1), trade(20.0, index=2)]
        report = outcome_of(trades)

        # 1050 peak, then 970: drawdown 80.
        assert report.maximum_drawdown == pytest.approx(80.0)
        assert report.maximum_drawdown_percentage == pytest.approx(80.0 / 1050.0 * 100.0)
        assert report.net_profit == pytest.approx(-10.0)
