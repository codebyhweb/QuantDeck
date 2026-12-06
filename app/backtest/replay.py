"""Chronological candle-by-candle replay (requirements 5, 6, 13, 14, 15, 24).

The engine walks the entry timeframe's decision bars **in order, once**. For each
bar it:

1. advances the open position, if any, with that bar;
2. marks the account to market;
3. rebuilds the multi-timeframe state **as it was at that bar's close**;
4. asks Phase 2 for a decision;
5. opens a position when the answer is BUY or SELL and the slot is free.

The ordering in step 1 is the whole of requirement 24. A signal is decided at the
close of bar *B*, so the position is opened *after* bar *B* has already been used
to advance any existing position - which means bar *B*'s own high and low can
never touch the new position's stop. The bar that can stop a trade out is the bar
after the one that produced it.

Requirements 13 and 16 forbid the other obvious shortcut, which is to compute
every indicator once over the whole dataset and then read rows off it. The replay
builds each decision's inputs from a window that ends at the decision moment, so
a value computed for a later bar simply does not exist yet from the strategy's
point of view. `tests/test_backtest_replay.py` poisons future bars and asserts
that no earlier decision moves.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Sequence

import pandas as pd

from app.analysis.context import build_context
from app.backtest.data import HistoricalDataset, bars_of, window_as_of
from app.backtest.execution import (
    EntryPlan,
    PositionMonitor,
    SimulationOutcome,
    entry_fill_price,
)
from app.backtest.models import (
    REJECTION_INVALID_PLAN,
    REJECTION_OPEN_TRADE_EXISTS,
    EquityPoint,
    ReplayStatistics,
    SimulatedTrade,
    SkippedSignal,
    TradeResult,
    classify_wait,
)
from app.backtest.pnl import InstrumentSpec
from app.backtest.account import EquityTracker
from app.backtest.settings import BacktestSettings
from app.signals.models import DIRECTION_LONG, SIGNAL_BUY, SIGNAL_SELL
from app.signals.settings import StrategySettings
from app.signals.strategy import TrendPullbackV1

logger = logging.getLogger(__name__)

#: How often to report progress on a long replay. A year of M15 is ~25,000
#: decisions, which takes minutes; silence for minutes looks like a hang.
PROGRESS_EVERY = 2_000


@dataclass(frozen=True, slots=True)
class ReplayResult:
    """Everything one symbol's replay produced."""

    symbol: str
    timeframe: str
    trades: tuple[SimulatedTrade, ...]
    skipped: tuple[SkippedSignal, ...]
    equity: tuple[EquityPoint, ...]
    statistics: ReplayStatistics
    wait_reasons: Mapping[str, int]
    replay_seconds: float
    unrealized_pnl: float
    maximum_drawdown: float
    maximum_drawdown_percentage: float
    peak_equity: float
    final_balance: float


@dataclass(slots=True)
class _OpenPosition:
    """An open position plus the information needed to write its final record."""

    monitor: PositionMonitor
    symbol: str
    timeframe: str
    strategy_name: str
    strategy_version: str
    signal_timestamp: datetime
    direction: str
    spread_points: float
    signal_score: int
    context_snapshot: Mapping[str, Any] = field(default_factory=dict)


class ReplayEngine:
    """Replays one symbol's dataset through the unchanged Phase 2 strategy."""

    def __init__(
        self,
        dataset: HistoricalDataset,
        *,
        strategy_settings: StrategySettings,
        backtest_settings: BacktestSettings,
        spec: InstrumentSpec,
        strategy: TrendPullbackV1 | None = None,
    ) -> None:
        self.dataset = dataset
        self.strategy_settings = strategy_settings
        self.settings = backtest_settings
        self.spec = spec
        # Reused, not reimplemented: the backtester's whole claim is that it
        # measures *this* strategy (requirement 17).
        self.strategy = strategy or TrendPullbackV1(settings=strategy_settings)
        self.entry_bars = bars_of(dataset.entry_frame)
        self.decision_times = set(dataset.decisions)

    # -- public API --------------------------------------------------------
    def run(self) -> ReplayResult:
        if self.dataset.blocked:
            raise ValueError("The dataset is blocked; a replay must not run on it.")

        started = time.perf_counter()
        tracker = EquityTracker(initial_balance=self.settings.initial_balance)
        trades: list[SimulatedTrade] = []
        skipped: list[SkippedSignal] = []
        wait_reasons: dict[str, int] = {}
        open_position: _OpenPosition | None = None

        decisions = buy = sell = wait = 0
        first_decision: datetime | None = None
        last_decision: datetime | None = None
        last_close: float | None = None

        for index, bar in enumerate(self.entry_bars):
            last_close = bar.close

            # 1. The bar acts on a position opened by an EARLIER bar (req. 24).
            if open_position is not None and open_position.monitor.is_open:
                open_position.monitor.advance(bar)
                if not open_position.monitor.is_open:
                    trade = self._close_position(open_position, tracker)
                    trades.append(trade)
                    open_position = None

            # 2. Mark the account to market at this bar's close.
            open_pnl = (
                open_position.monitor.settle(last_price=bar.close).net_pnl
                if open_position is not None
                else 0.0
            )
            tracker.mark(bar.timestamp, open_pnl)

            if bar.timestamp not in self.decision_times:
                continue

            # 3. Rebuild the state that existed at this bar's close (req. 15).
            decision = self._decide(bar)
            decisions += 1
            first_decision = first_decision or bar.timestamp
            last_decision = bar.timestamp
            if decisions % PROGRESS_EVERY == 0:
                logger.info(
                    "%s: %d/%d decision(s) replayed (%.0fs elapsed)",
                    self.dataset.request.symbol,
                    decisions,
                    len(self.dataset.decisions),
                    time.perf_counter() - started,
                )

            signal = decision.signal_type
            if signal == SIGNAL_BUY:
                buy += 1
            elif signal == SIGNAL_SELL:
                sell += 1
            else:
                wait += 1
                reason = classify_wait(decision)
                wait_reasons[reason] = wait_reasons.get(reason, 0) + 1
                continue

            # 4. A trade is possible. One at a time (req. 26), never stacked.
            if open_position is not None and open_position.monitor.is_open:
                skipped.append(
                    SkippedSignal(
                        symbol=self.dataset.request.symbol,
                        timeframe=self.dataset.request.timeframe,
                        signal_timestamp=bar.timestamp,
                        direction=decision.direction or "",
                        signal_score=decision.score,
                        reason=REJECTION_OPEN_TRADE_EXISTS,
                    )
                )
                continue

            plan = decision.plan
            entry_plan = self._entry_plan(decision, plan)
            if entry_plan is None:
                skipped.append(
                    SkippedSignal(
                        symbol=self.dataset.request.symbol,
                        timeframe=self.dataset.request.timeframe,
                        signal_timestamp=bar.timestamp,
                        direction=decision.direction or "",
                        signal_score=decision.score,
                        reason=f"{REJECTION_INVALID_PLAN} ({plan.reason if plan else 'no plan'})",
                    )
                )
                continue

            open_position = self._open_position(decision, entry_plan, bar)

        # 5. Anything still open at the end is unrealised (req. 68), never a win
        #    or a loss.
        unrealized = 0.0
        if open_position is not None and open_position.monitor.is_open:
            trade = self._close_position(
                open_position, tracker, unrealized=True, last_price=last_close
            )
            trades.append(trade)
            unrealized = trade.net_pnl
            open_position = None

        replay_seconds = time.perf_counter() - started
        statistics = ReplayStatistics(
            decisions=decisions,
            buy_signals=buy,
            sell_signals=sell,
            wait_signals=wait,
            trades_opened=sum(1 for trade in trades if trade.result != TradeResult.SKIPPED),
            trades_closed=sum(
                1
                for trade in trades
                if trade.result in (TradeResult.WIN, TradeResult.LOSS, TradeResult.BREAKEVEN)
            ),
            trades_open_at_end=sum(1 for trade in trades if trade.result == TradeResult.OPEN_AT_END),
            skipped_signals=len(skipped),
            first_decision=first_decision,
            last_decision=last_decision,
        )
        return ReplayResult(
            symbol=self.dataset.request.symbol,
            timeframe=self.dataset.request.timeframe,
            trades=tuple(trades),
            skipped=tuple(skipped),
            equity=tracker.points,
            statistics=statistics,
            wait_reasons=dict(sorted(wait_reasons.items())),
            replay_seconds=replay_seconds,
            unrealized_pnl=unrealized,
            maximum_drawdown=tracker.maximum_drawdown,
            maximum_drawdown_percentage=tracker.maximum_drawdown_percentage,
            peak_equity=tracker.peak_equity,
            final_balance=tracker.balance,
        )

    # -- internals ---------------------------------------------------------
    def _decide(self, bar: Any) -> Any:
        """Run Phase 2 for one decision moment, on data ending at that moment."""
        needed = self._bars_needed
        frames: dict[str, pd.DataFrame] = {}
        for timeframe in (self.dataset.request.timeframe, *self.dataset.request.context_timeframes):
            frame = self.dataset.frames.get(timeframe)
            if frame is None:
                continue
            window = window_as_of(frame, bar.timestamp, needed)
            if len(window):
                frames[timeframe] = window.reset_index(drop=True)

        moment = bar.timestamp + self._entry_step
        # Requirement 11 in Phase 2 exists to stop a *live* run analysing a bar
        # captured mid-formation. A replay's provenance is settled by the data
        # quality gate instead, so the completeness check is told the dataset is
        # final - which is also what makes a replay reproducible: the live sync
        # trail changes every day, so consulting it would change yesterday's
        # backtest tomorrow.
        context = build_context(
            self.dataset.request.symbol,
            frames,
            self.strategy_settings,
            moment,
            digits=self.spec.digits,
            point=self.spec.point,
            last_sync_completed_at=moment if self.settings.assume_final_bars else None,
        )
        return self.strategy.evaluate(context)

    def _entry_plan(self, decision: Any, plan: Any) -> EntryPlan | None:
        if plan is None or not plan.valid:
            return None
        entry_plan = EntryPlan(
            direction=decision.direction or DIRECTION_LONG,
            reference_entry=float(plan.reference_entry),
            stop_loss=float(plan.stop_loss),
            take_profit=float(plan.take_profit),
            risk_distance=float(plan.risk),
            reward_distance=float(plan.reward),
            risk_reward=float(plan.risk_reward),
            signal_score=int(decision.score),
        )
        return None if entry_plan.validate() else entry_plan

    def _open_position(self, decision: Any, plan: EntryPlan, bar: Any) -> _OpenPosition:
        entry_price, spread_price = entry_fill_price(
            plan,
            spec=self.spec,
            settings=self.settings,
            spread_points=bar.spread,
        )
        monitor = PositionMonitor(
            plan,
            spec=self.spec,
            settings=self.settings,
            lots=self.settings.lot_size,
            entry_price=entry_price,
            entry_timestamp=bar.timestamp,
            spread_price=spread_price,
        )
        return _OpenPosition(
            monitor=monitor,
            symbol=self.dataset.request.symbol,
            timeframe=self.dataset.request.timeframe,
            strategy_name=self.strategy.name,
            strategy_version=self.strategy.version,
            signal_timestamp=bar.timestamp,
            direction=plan.direction,
            spread_points=bar.spread,
            signal_score=plan.signal_score,
            context_snapshot=dict(decision.context_snapshot or {}),
        )

    def _close_position(
        self,
        position: _OpenPosition,
        tracker: EquityTracker,
        *,
        unrealized: bool = False,
        last_price: float | None = None,
    ) -> SimulatedTrade:
        """Price the position and, when it really closed, apply it to the balance.

        An open-at-end position is marked to the final close but its PnL is *not*
        added to the balance: it never happened, and requirement 68 keeps it out
        of the realised statistics.
        """
        outcome = position.monitor.settle(last_price=last_price)
        if not unrealized:
            tracker.settle(outcome.net_pnl)
        return build_trade(position, outcome)

    @property
    def _bars_needed(self) -> int:
        """Bars per timeframe per decision. Cached; it never changes mid-run."""
        cached = getattr(self, "_needed_cache", None)
        if cached is None:
            cached = self.dataset.request.load_bars
            self._needed_cache = cached
        return cached

    @property
    def _entry_step(self):
        from app.timeframes import timeframe_delta

        return timeframe_delta(self.dataset.request.timeframe)


def build_trade(position: _OpenPosition, outcome: SimulationOutcome) -> SimulatedTrade:
    """Assemble the stored record of one simulated trade (requirement 38)."""
    exit_fill = outcome.exit
    duration = (
        (exit_fill.timestamp - outcome.entry_timestamp).total_seconds()
        if exit_fill is not None
        else 0.0
    )
    return SimulatedTrade(
        symbol=position.symbol,
        timeframe=position.timeframe,
        strategy_name=position.strategy_name,
        strategy_version=position.strategy_version,
        signal_timestamp=position.signal_timestamp,
        entry_timestamp=outcome.entry_timestamp,
        exit_timestamp=(exit_fill.timestamp if exit_fill is not None else None),
        direction=position.direction,
        state=outcome.state,
        result=outcome.result,
        exit_reason=(exit_fill.reason if exit_fill is not None else None),
        reference_entry=outcome.plan.reference_entry,
        entry_price=outcome.entry_price,
        stop_loss=outcome.plan.stop_loss,
        take_profit=outcome.plan.take_profit,
        exit_price=outcome.exit_price,
        lot_size=position.monitor.lots,
        risk_distance=outcome.plan.risk_distance,
        reward_distance=outcome.plan.reward_distance,
        risk_reward=outcome.plan.risk_reward,
        gross_pnl=outcome.gross_pnl,
        commission=outcome.commission,
        swap=outcome.swap,
        slippage_cost=outcome.slippage_cost,
        spread_cost=outcome.spread_cost,
        net_pnl=outcome.net_pnl,
        r_multiple=outcome.r_multiple,
        bars_held=outcome.bars_held,
        duration_seconds=duration,
        signal_score=position.signal_score,
        gapped=bool(exit_fill.gapped) if exit_fill is not None else False,
        context_snapshot=position.context_snapshot,
    )


def replay_symbol(
    dataset: HistoricalDataset,
    *,
    strategy_settings: StrategySettings,
    backtest_settings: BacktestSettings,
    spec: InstrumentSpec,
    strategy: TrendPullbackV1 | None = None,
) -> ReplayResult:
    """Convenience wrapper: build an engine and run it."""
    return ReplayEngine(
        dataset,
        strategy_settings=strategy_settings,
        backtest_settings=backtest_settings,
        spec=spec,
        strategy=strategy,
    ).run()


__all__ = [
    "PROGRESS_EVERY",
    "ReplayEngine",
    "ReplayResult",
    "build_trade",
    "replay_symbol",
]
