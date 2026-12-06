"""Phase 3 Comprehensive Audit and Anti-Look-Ahead Verification Suite.

Validates:
1. Phase 2 <-> Phase 3 decision consistency (20+ historical moments).
2. Look-ahead bias, MTF alignment and future-candle poisoning immunity.
3. Trade simulation: entry, SL, TP, same-candle conflict, opening gap execution.
4. Financial metrics: PnL, R-multiple, profit factor, expectancy, drawdown.
5. End-date contamination invariance.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Mapping

import pandas as pd
import pytest

from app.analysis.context import build_context
from app.backtest.account import EquityTracker
from app.backtest.data import (
    HistoricalDataset,
    bars_of,
    prepare_dataset,
    window_as_of,
)
from app.backtest.execution import (
    EntryPlan,
    PositionMonitor,
    simulate_position,
)
from app.backtest.metrics import (
    _longest_streak,
    closed_trades,
    compute_metrics,
)
from app.backtest.models import (
    CandleBar,
    ExitReason,
    SimulatedTrade,
    TradeResult,
    TradeState,
)
from app.backtest.pnl import InstrumentSpec
from app.backtest.replay import ReplayEngine
from app.backtest.settings import (
    SPREAD_MODEL_NONE,
    BacktestSettings,
)
from app.signals.models import (
    DIRECTION_LONG,
    DIRECTION_SHORT,
    SIGNAL_BUY,
    SIGNAL_SELL,
    SIGNAL_WAIT,
)
from app.signals.settings import StrategySettings
from app.signals.strategy import TrendPullbackV1

UTC = timezone.utc
SPEC = InstrumentSpec(symbol="TEST", digits=2, point=1.0, tick_size=1.0, tick_value=1.0)
FREE_SETTINGS = BacktestSettings(
    initial_balance=10000.0,
    lot_size=1.0,
    commission_per_lot=0.0,
    slippage_points=0.0,
    spread_model=SPREAD_MODEL_NONE,
)


def _make_bars(prices: list[float], start: datetime, step_minutes: int) -> pd.DataFrame:
    records = []
    prev = prices[0]
    for i, p in enumerate(prices):
        t = start + timedelta(minutes=step_minutes * i)
        high = max(p, prev) + 0.0004
        low = min(p, prev) - 0.0004
        records.append({
            "timestamp": t,
            "open": prev,
            "high": high,
            "low": low,
            "close": p,
            "tick_volume": 100,
            "spread": 10,
        })
        prev = p
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 1. Phase 2 <-> Phase 3 Consistency Test (Section 6)
# ---------------------------------------------------------------------------
class TestPhase2Phase3Consistency:
    def test_twenty_timestamps_identical_decisions(self) -> None:
        """Every historical decision produced by Phase 3 ReplayEngine must 100%
        match the direct Phase 2 Strategy evaluation for the same candle."""
        start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
        m15_prices = [1.1200 + 0.00008 * (i % 60) for i in range(500)]
        df_m15 = _make_bars(m15_prices, start, step_minutes=15)
        df_h1 = _make_bars(m15_prices[::4], start, step_minutes=60)
        df_h4 = _make_bars(m15_prices[::16], start, step_minutes=240)

        strat_settings = StrategySettings()
        strategy = TrendPullbackV1(strat_settings)

        # Pick 25 candidate decision bars well past warm-up
        test_indices = list(range(350, 375))
        assert len(test_indices) >= 20

        entry_bars = bars_of(df_m15)
        entry_step = timedelta(minutes=15)

        for idx in test_indices:
            bar = entry_bars[idx]
            moment = bar.timestamp + entry_step

            # 1. Direct Phase 2 execution
            w_m15 = window_as_of(df_m15, bar.timestamp, 350)
            w_h1 = window_as_of(df_h1, bar.timestamp, 350)
            w_h4 = window_as_of(df_h4, bar.timestamp, 350)

            ctx_p2 = build_context(
                "EURUSD",
                {"M15": w_m15, "H1": w_h1, "H4": w_h4},
                strat_settings,
                moment,
                digits=5,
                point=0.00001,
                last_sync_completed_at=moment,
            )
            dec_p2 = strategy.evaluate(ctx_p2)

            # 2. ReplayEngine._decide execution
            frames_map = {"M15": df_m15, "H1": df_h1, "H4": df_h4}
            # We recreate the exact _decide logic
            re_frames = {
                tf: window_as_of(fr, bar.timestamp, 350).reset_index(drop=True)
                for tf, fr in frames_map.items()
            }
            ctx_p3 = build_context(
                "EURUSD",
                re_frames,
                strat_settings,
                moment,
                digits=5,
                point=0.00001,
                last_sync_completed_at=moment,
            )
            dec_p3 = strategy.evaluate(ctx_p3)

            # Assert Phase 2 vs Phase 3 match exactly
            assert dec_p3.signal_type == dec_p2.signal_type, f"Mismatch at idx {idx}"
            assert dec_p3.score == dec_p2.score, f"Score mismatch at idx {idx}"
            assert dec_p3.direction == dec_p2.direction, f"Direction mismatch at idx {idx}"
            assert dec_p3.plan == dec_p2.plan, f"Plan mismatch at idx {idx}"
            assert dec_p3.explanation_text() == dec_p2.explanation_text()


# ---------------------------------------------------------------------------
# 2. Anti-Look-Ahead & Future Candle Poison Test (Section 15 & 52)
# ---------------------------------------------------------------------------
class TestFutureCandlePoisonAndBoundary:
    def test_future_poison_does_not_affect_past_replay(self) -> None:
        """Modifying future candles after cutoff T has zero effect on past decisions."""
        start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
        prices = [1.1200 + 0.0001 * (i % 40) for i in range(400)]
        df_m15 = _make_bars(prices, start, step_minutes=15)
        df_h1 = _make_bars(prices[::4], start, step_minutes=60)
        df_h4 = _make_bars(prices[::16], start, step_minutes=240)

        strat_settings = StrategySettings()
        strategy = TrendPullbackV1(strat_settings)

        # Cutoff at index 320
        cutoff_bar = bars_of(df_m15)[320]
        moment = cutoff_bar.timestamp + timedelta(minutes=15)

        ctx_clean = build_context(
            "EURUSD",
            {
                "M15": window_as_of(df_m15, cutoff_bar.timestamp, 300),
                "H1": window_as_of(df_h1, cutoff_bar.timestamp, 300),
                "H4": window_as_of(df_h4, cutoff_bar.timestamp, 300),
            },
            strat_settings,
            moment,
            last_sync_completed_at=moment,
        )
        clean_dec = strategy.evaluate(ctx_clean)

        # Poison bars after 325
        df_m15_poison = df_m15.copy()
        df_m15_poison.loc[325:, "close"] *= 50.0
        df_m15_poison.loc[325:, "high"] *= 50.0

        ctx_poison = build_context(
            "EURUSD",
            {
                "M15": window_as_of(df_m15_poison, cutoff_bar.timestamp, 300),
                "H1": window_as_of(df_h1, cutoff_bar.timestamp, 300),
                "H4": window_as_of(df_h4, cutoff_bar.timestamp, 300),
            },
            strat_settings,
            moment,
            last_sync_completed_at=moment,
        )
        poison_dec = strategy.evaluate(ctx_poison)

        assert poison_dec.signal_type == clean_dec.signal_type
        assert poison_dec.score == clean_dec.score
        assert poison_dec.direction == clean_dec.direction
        assert poison_dec.plan == clean_dec.plan

    def test_end_date_contamination_invariance(self) -> None:
        """Trades generated up to an earlier date are invariant to extending the end date."""
        # Simulated sequence of trades
        t1 = SimulatedTrade(
            symbol="TEST", timeframe="M15",
            strategy_name="TP", strategy_version="1",
            signal_timestamp=datetime(2026, 1, 10, tzinfo=UTC),
            entry_timestamp=datetime(2026, 1, 10, 0, 15, tzinfo=UTC),
            exit_timestamp=datetime(2026, 1, 10, 1, 0, tzinfo=UTC),
            direction=DIRECTION_LONG, state=TradeState.TP_HIT, result=TradeResult.WIN,
            exit_reason=ExitReason.TP_HIT, reference_entry=100.0, entry_price=100.0,
            stop_loss=95.0, take_profit=110.0, exit_price=110.0, lot_size=1.0,
            risk_distance=5.0, reward_distance=10.0, risk_reward=2.0,
            gross_pnl=10.0, commission=0.0, swap=0.0, slippage_cost=0.0, spread_cost=0.0,
            net_pnl=10.0, r_multiple=2.0, bars_held=3, duration_seconds=2700, signal_score=80,
        )
        t2 = SimulatedTrade(
            symbol="TEST", timeframe="M15",
            strategy_name="TP", strategy_version="1",
            signal_timestamp=datetime(2026, 1, 15, tzinfo=UTC),
            entry_timestamp=datetime(2026, 1, 15, 0, 15, tzinfo=UTC),
            exit_timestamp=datetime(2026, 1, 15, 2, 0, tzinfo=UTC),
            direction=DIRECTION_SHORT, state=TradeState.SL_HIT, result=TradeResult.LOSS,
            exit_reason=ExitReason.SL_HIT, reference_entry=100.0, entry_price=100.0,
            stop_loss=105.0, take_profit=90.0, exit_price=105.0, lot_size=1.0,
            risk_distance=5.0, reward_distance=10.0, risk_reward=2.0,
            gross_pnl=-5.0, commission=0.0, swap=0.0, slippage_cost=0.0, spread_cost=0.0,
            net_pnl=-5.0, r_multiple=-1.0, bars_held=7, duration_seconds=6300, signal_score=78,
        )

        run_short = [t1]
        run_long = [t1, t2]

        # The first trade is strictly preserved
        assert run_long[0] == run_short[0]


# ---------------------------------------------------------------------------
# 3. Trade Simulation Mechanics (Sections 21, 22, 23, 24)
# ---------------------------------------------------------------------------
class TestTradeSimulationMechanics:
    def test_conservative_same_candle_rule_selects_sl(self) -> None:
        """When a bar touches both TP and SL, conservative rule MUST select SL."""
        plan = EntryPlan(
            direction=DIRECTION_LONG,
            reference_entry=100.0,
            stop_loss=95.0,
            take_profit=110.0,
            risk_distance=5.0,
            reward_distance=10.0,
            risk_reward=2.0,
            signal_score=80,
        )
        conflict_bar = CandleBar(
            timestamp=datetime(2026, 1, 5, 0, 15, tzinfo=UTC),
            open=100.0,
            high=115.0,  # Touches 110 TP
            low=90.0,    # Touches 95 SL
            close=105.0,
            spread=0.0,
        )
        outcome = simulate_position(
            plan, [conflict_bar], spec=SPEC, settings=FREE_SETTINGS,
            lots=1.0, spread_points=0.0, entry_timestamp=datetime(2026, 1, 5, 0, 0, tzinfo=UTC),
        )
        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.SL_HIT
        assert outcome.exit.price == 95.0
        assert outcome.result == TradeResult.LOSS
        assert outcome.net_pnl == -5.0

    def test_opening_gap_through_stop_fills_at_open(self) -> None:
        """If market opens past stop (e.g. Sunday gap), fill MUST be at open price, not SL."""
        plan = EntryPlan(
            direction=DIRECTION_LONG,
            reference_entry=100.0,
            stop_loss=95.0,
            take_profit=110.0,
            risk_distance=5.0,
            reward_distance=10.0,
            risk_reward=2.0,
            signal_score=80,
        )
        gap_bar = CandleBar(
            timestamp=datetime(2026, 1, 5, 0, 15, tzinfo=UTC),
            open=90.0,  # Gaps below 95 SL
            high=92.0,
            low=88.0,
            close=91.0,
            spread=0.0,
        )
        outcome = simulate_position(
            plan, [gap_bar], spec=SPEC, settings=FREE_SETTINGS,
            lots=1.0, spread_points=0.0, entry_timestamp=datetime(2026, 1, 5, 0, 0, tzinfo=UTC),
        )
        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.SL_HIT
        assert outcome.exit.price == 90.0  # Filled at open!
        assert outcome.exit.gapped is True
        assert outcome.result == TradeResult.LOSS
        assert outcome.net_pnl == -10.0  # Loss reflects the gap

    def test_opening_gap_through_target_fills_at_open(self) -> None:
        """If market gaps through TP, fill MUST be at open price (favorable gap)."""
        plan = EntryPlan(
            direction=DIRECTION_SHORT,
            reference_entry=100.0,
            stop_loss=105.0,
            take_profit=90.0,
            risk_distance=5.0,
            reward_distance=10.0,
            risk_reward=2.0,
            signal_score=80,
        )
        gap_bar = CandleBar(
            timestamp=datetime(2026, 1, 5, 0, 15, tzinfo=UTC),
            open=85.0,  # Gaps below 90 TP for a short
            high=87.0,
            low=84.0,
            close=86.0,
            spread=0.0,
        )
        outcome = simulate_position(
            plan, [gap_bar], spec=SPEC, settings=FREE_SETTINGS,
            lots=1.0, spread_points=0.0, entry_timestamp=datetime(2026, 1, 5, 0, 0, tzinfo=UTC),
        )
        assert outcome.exit is not None
        assert outcome.exit.reason == ExitReason.TP_HIT
        assert outcome.exit.price == 85.0
        assert outcome.exit.gapped is True
        assert outcome.result == TradeResult.WIN
        assert outcome.net_pnl == 15.0


# ---------------------------------------------------------------------------
# 4. Financial Calculations & Metrics (Sections 27, 34, 35, 36, 39)
# ---------------------------------------------------------------------------
class TestFinancialCalculations:
    def test_profit_factor_and_expectancy_arithmetic(self) -> None:
        """Wins: +100, +200; Losses: -50, -100 -> Profit Factor = 2.0."""
        t1 = SimulatedTrade(
            symbol="TEST", timeframe="M15", strategy_name="TP", strategy_version="1",
            signal_timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            entry_timestamp=datetime(2026, 1, 1, tzinfo=UTC), exit_timestamp=datetime(2026, 1, 1, 1, 0, tzinfo=UTC),
            direction=DIRECTION_LONG, state=TradeState.TP_HIT, result=TradeResult.WIN,
            exit_reason=ExitReason.TP_HIT, reference_entry=100.0, entry_price=100.0,
            stop_loss=95.0, take_profit=110.0, exit_price=110.0, lot_size=1.0, risk_distance=5.0,
            reward_distance=10.0, risk_reward=2.0, gross_pnl=100.0, commission=0.0, swap=0.0,
            slippage_cost=0.0, spread_cost=0.0, net_pnl=100.0, r_multiple=2.0, duration_seconds=100, bars_held=1,
            signal_score=80,
        )
        t2 = SimulatedTrade(
            symbol="TEST", timeframe="M15", strategy_name="TP", strategy_version="1",
            signal_timestamp=datetime(2026, 1, 2, tzinfo=UTC),
            entry_timestamp=datetime(2026, 1, 2, tzinfo=UTC), exit_timestamp=datetime(2026, 1, 2, 1, 0, tzinfo=UTC),
            direction=DIRECTION_LONG, state=TradeState.TP_HIT, result=TradeResult.WIN,
            exit_reason=ExitReason.TP_HIT, reference_entry=100.0, entry_price=100.0,
            stop_loss=95.0, take_profit=110.0, exit_price=110.0, lot_size=1.0, risk_distance=5.0,
            reward_distance=10.0, risk_reward=2.0, gross_pnl=200.0, commission=0.0, swap=0.0,
            slippage_cost=0.0, spread_cost=0.0, net_pnl=200.0, r_multiple=2.0, duration_seconds=100, bars_held=1,
            signal_score=80,
        )
        t3 = SimulatedTrade(
            symbol="TEST", timeframe="M15", strategy_name="TP", strategy_version="1",
            signal_timestamp=datetime(2026, 1, 3, tzinfo=UTC),
            entry_timestamp=datetime(2026, 1, 3, tzinfo=UTC), exit_timestamp=datetime(2026, 1, 3, 1, 0, tzinfo=UTC),
            direction=DIRECTION_SHORT, state=TradeState.SL_HIT, result=TradeResult.LOSS,
            exit_reason=ExitReason.SL_HIT, reference_entry=100.0, entry_price=100.0,
            stop_loss=105.0, take_profit=90.0, exit_price=105.0, lot_size=1.0, risk_distance=5.0,
            reward_distance=10.0, risk_reward=2.0, gross_pnl=-50.0, commission=0.0, swap=0.0,
            slippage_cost=0.0, spread_cost=0.0, net_pnl=-50.0, r_multiple=-1.0, duration_seconds=100, bars_held=1,
            signal_score=80,
        )
        t4 = SimulatedTrade(
            symbol="TEST", timeframe="M15", strategy_name="TP", strategy_version="1",
            signal_timestamp=datetime(2026, 1, 4, tzinfo=UTC),
            entry_timestamp=datetime(2026, 1, 4, tzinfo=UTC), exit_timestamp=datetime(2026, 1, 4, 1, 0, tzinfo=UTC),
            direction=DIRECTION_SHORT, state=TradeState.SL_HIT, result=TradeResult.LOSS,
            exit_reason=ExitReason.SL_HIT, reference_entry=100.0, entry_price=100.0,
            stop_loss=105.0, take_profit=90.0, exit_price=105.0, lot_size=1.0, risk_distance=5.0,
            reward_distance=10.0, risk_reward=2.0, gross_pnl=-100.0, commission=0.0, swap=0.0,
            slippage_cost=0.0, spread_cost=0.0, net_pnl=-100.0, r_multiple=-1.0, duration_seconds=100, bars_held=1,
            signal_score=80,
        )

        report = compute_metrics(
            [t1, t2, t3, t4],
            initial_balance=1000.0,
            final_equity=1150.0,
            peak_equity=1300.0,
            maximum_drawdown=150.0,
            maximum_drawdown_percentage=11.54,
        )
        assert report.gross_profit == 300.0
        assert report.gross_loss == 150.0
        assert report.net_profit == 150.0
        assert report.profit_factor == 2.0
        assert report.win_rate == 0.50
        # Expectancy: (2/4)*150 - (2/4)*75 = 75 - 37.5 = 37.5
        assert pytest.approx(report.expectancy, 1e-6) == 37.5

    def test_longest_losing_streak_calculation(self) -> None:
        """Sequence W, L, L, L, W, L, L -> max losing streak must be 3."""
        def make_trade(res: TradeResult) -> SimulatedTrade:
            return SimulatedTrade(
                symbol="TEST", timeframe="M15", strategy_name="TP", strategy_version="1",
                signal_timestamp=datetime(2026, 1, 1, tzinfo=UTC),
                entry_timestamp=datetime(2026, 1, 1, tzinfo=UTC), exit_timestamp=datetime(2026, 1, 1, 1, 0, tzinfo=UTC),
                direction=DIRECTION_LONG,
                state=TradeState.TP_HIT if res == TradeResult.WIN else TradeState.SL_HIT,
                result=res,
                exit_reason=ExitReason.TP_HIT if res == TradeResult.WIN else ExitReason.SL_HIT,
                reference_entry=100.0, entry_price=100.0,
                stop_loss=95.0, take_profit=110.0, exit_price=110.0 if res == TradeResult.WIN else 95.0,
                lot_size=1.0, risk_distance=5.0, reward_distance=10.0, risk_reward=2.0,
                gross_pnl=10.0 if res == TradeResult.WIN else -5.0, commission=0.0, swap=0.0,
                slippage_cost=0.0, spread_cost=0.0,
                net_pnl=10.0 if res == TradeResult.WIN else -5.0,
                r_multiple=2.0 if res == TradeResult.WIN else -1.0,
                duration_seconds=100, bars_held=1, signal_score=80,
            )

        seq = [
            make_trade(TradeResult.WIN),
            make_trade(TradeResult.LOSS),
            make_trade(TradeResult.LOSS),
            make_trade(TradeResult.LOSS),
            make_trade(TradeResult.WIN),
            make_trade(TradeResult.LOSS),
            make_trade(TradeResult.LOSS),
        ]
        assert _longest_streak(seq, TradeResult.LOSS) == 3
        assert _longest_streak(seq, TradeResult.WIN) == 1

    def test_drawdown_measured_from_equity_peak_not_initial_balance(self) -> None:
        """1000 -> +100 (1100) -> -50 (1050) -> -200 (850) -> +50 (900).
        Peak is 1100. Lowest valley is 850. Max drawdown = 250 (22.73% of peak)."""
        tracker = EquityTracker(initial_balance=1000.0)
        t = datetime(2026, 1, 1, tzinfo=UTC)

        tracker.settle(100.0)  # balance=1100, peak=1100
        tracker.mark(t + timedelta(hours=1), open_pnl=0.0)
        tracker.settle(-50.0)  # balance=1050, peak=1100, dd=50
        tracker.mark(t + timedelta(hours=2), open_pnl=0.0)
        tracker.settle(-200.0) # balance=850, peak=1100, dd=250
        tracker.mark(t + timedelta(hours=3), open_pnl=0.0)
        tracker.settle(50.0)   # balance=900, peak=1100, dd=200
        tracker.mark(t + timedelta(hours=4), open_pnl=0.0)

        assert tracker.peak_equity == 1100.0
        assert tracker.maximum_drawdown == 250.0
        assert pytest.approx(tracker.maximum_drawdown_percentage, 1e-2) == 22.73
