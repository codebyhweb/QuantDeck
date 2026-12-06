"""Tests for chronological replay, MTF reconstruction, consistency and no-lookahead bias.

Requirements:
5, 6, 13, 14, 15, 16, 17, 24, 60, 61, 62, 63, 64, 65, 66, 67, 68, 80, 81, 82, 83, 84.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.analysis.context import build_context
from app.backtest.data import (
    HistoricalDataset,
    bars_of,
    config_hash,
    prepare_dataset,
    warmup_lookback,
    window_as_of,
)
from app.backtest.models import ExitReason, TradeResult, TradeState
from app.backtest.pnl import InstrumentSpec
from app.backtest.replay import ReplayEngine, replay_symbol
from app.backtest.settings import BacktestSettings
from app.database.connection import Database
from app.database.repositories import Repositories
from app.database.schema import create_schema
from app.services.backtest_service import BacktestService
from app.signals.settings import StrategySettings
from app.signals.strategy import TrendPullbackV1
from tests.conftest import candle, make_frame

UTC = timezone.utc
SPEC = InstrumentSpec(symbol="EURUSD", digits=5, point=0.00001, tick_size=0.00001, tick_value=1.0)
SETTINGS = BacktestSettings(
    initial_balance=1000.0,
    lot_size=0.01,
    commission_per_lot=0.0,
    slippage_points=0.0,
    spread_model="none",
)
STRAT_SETTINGS = StrategySettings()


def _build_synthetic_dataset(
    start: datetime,
    m15_count: int = 1500,
    base_price: float = 1.1000,
    trend_slope: float = 0.00003,
) -> dict[str, pd.DataFrame]:
    """Create aligned M15, H1, H4 data frames with enough history for warm-up."""
    m15_rows = []
    for i in range(m15_count):
        t = start + timedelta(minutes=15 * i)
        p = base_price + i * trend_slope
        osc = 0.0004 * np.sin(i / 5.0)
        close_p = round(p + osc, 5)
        m15_rows.append(
            candle(
                t,
                open_=round(close_p - 0.0001, 5),
                high=round(close_p + 0.0003, 5),
                low=round(close_p - 0.0003, 5),
                close=close_p,
                spread=10,
            )
        )
    m15_frame = make_frame(m15_rows)

    h1_count = (m15_count * 15) // 60 + 5
    h1_rows = []
    for i in range(h1_count):
        t = start + timedelta(hours=i)
        p = round(base_price + (i * 4) * trend_slope, 5)
        h1_rows.append(
            candle(
                t,
                open_=round(p - 0.0002, 5),
                high=round(p + 0.0006, 5),
                low=round(p - 0.0005, 5),
                close=round(p + 0.0002, 5),
                spread=10,
            )
        )
    h1_frame = make_frame(h1_rows)

    h4_count = (m15_count * 15) // 240 + 5
    h4_rows = []
    for i in range(h4_count):
        t = start + timedelta(hours=4 * i)
        p = round(base_price + (i * 16) * trend_slope, 5)
        h4_rows.append(
            candle(
                t,
                open_=round(p - 0.0005, 5),
                high=round(p + 0.0015, 5),
                low=round(p - 0.0010, 5),
                close=round(p + 0.0008, 5),
                spread=10,
            )
        )
    h4_frame = make_frame(h4_rows)

    return {"M15": m15_frame, "H1": h1_frame, "H4": h4_frame}


class TestMultiTimeframeReconstruction:
    """Requirement 15: determine latest CLOSED H4, H1, M15 available at that exact moment."""

    def test_window_as_of_excludes_future_and_open_bars(self) -> None:
        start = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)
        frames = _build_synthetic_dataset(start, m15_count=200)
        h1_frame = frames["H1"]

        moment = datetime(2026, 1, 5, 10, 15, tzinfo=UTC)
        h1_window = window_as_of(h1_frame, moment, needed=50)

        assert not h1_window.empty
        latest_h1_open = h1_window.iloc[-1]["timestamp"].to_pydatetime()
        assert latest_h1_open == datetime(2026, 1, 5, 10, 0, tzinfo=UTC)

        ctx = build_context(
            "EURUSD",
            {"M15": frames["M15"], "H1": h1_frame, "H4": frames["H4"]},
            STRAT_SETTINGS,
            moment,
        )
        h1_closed = ctx.by_timeframe("H1").frame
        assert not h1_closed.empty
        # An H1 candle opening at 10:00 closes at 11:00, which is AFTER 10:15.
        # It must NOT be included in closed context.
        # The latest closed H1 candle must be the one that opened at 09:00.
        assert h1_closed.iloc[-1]["timestamp"].to_pydatetime() == datetime(
            2026, 1, 5, 9, 0, tzinfo=UTC
        )


class TestNoLookAheadBias:
    """Requirement 63: Future-data poison test.

    Modifying future candles must NOT alter any decision or trade prior to that moment.
    """

    def test_future_candle_poison_does_not_affect_past_decisions(self) -> None:
        start = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)
        raw_frames = _build_synthetic_dataset(start, m15_count=1200)

        # 10 days of warm-up = 60 H4 bars, sufficient for warmup_bars=50
        cutoff = start + timedelta(days=10)
        end = start + timedelta(days=12)

        def read_frame_a(name: str, _: datetime) -> pd.DataFrame:
            return raw_frames[name].copy()

        dataset_a = prepare_dataset(
            symbol="EURUSD",
            timeframe="M15",
            start=cutoff,
            end=end,
            context_timeframes=("H1", "H4"),
            warmup_bars=50,
            load_bars=60,
            read_frame=read_frame_a,
        )
        assert not dataset_a.blocked

        engine_a = ReplayEngine(
            dataset_a,
            strategy_settings=STRAT_SETTINGS,
            backtest_settings=SETTINGS,
            spec=SPEC,
        )
        res_a = engine_a.run()

        # Poison: modify all M15 candles after cutoff + 1 day
        poison_moment = cutoff + timedelta(days=1)
        poisoned_frames = {k: v.copy() for k, v in raw_frames.items()}
        mask = poisoned_frames["M15"]["timestamp"] >= pd.Timestamp(poison_moment)
        poisoned_frames["M15"].loc[mask, "open"] *= 2.0
        poisoned_frames["M15"].loc[mask, "high"] *= 2.5
        poisoned_frames["M15"].loc[mask, "low"] *= 1.5
        poisoned_frames["M15"].loc[mask, "close"] *= 2.0

        def read_frame_b(name: str, _: datetime) -> pd.DataFrame:
            return poisoned_frames[name].copy()

        dataset_b = prepare_dataset(
            symbol="EURUSD",
            timeframe="M15",
            start=cutoff,
            end=end,
            context_timeframes=("H1", "H4"),
            warmup_bars=50,
            load_bars=60,
            read_frame=read_frame_b,
        )

        engine_b = ReplayEngine(
            dataset_b,
            strategy_settings=STRAT_SETTINGS,
            backtest_settings=SETTINGS,
            spec=SPEC,
        )
        res_b = engine_b.run()

        trades_a_prior = [t for t in res_a.trades if t.entry_timestamp < poison_moment]
        trades_b_prior = [t for t in res_b.trades if t.entry_timestamp < poison_moment]

        assert len(trades_a_prior) == len(trades_b_prior)
        for ta, tb in zip(trades_a_prior, trades_b_prior):
            assert ta.signal_timestamp == tb.signal_timestamp
            assert ta.entry_timestamp == tb.entry_timestamp
            assert ta.direction == tb.direction
            assert ta.entry_price == tb.entry_price
            assert ta.stop_loss == tb.stop_loss
            assert ta.take_profit == tb.take_profit
            assert ta.signal_score == tb.signal_score


class TestPhase2Consistency:
    """Requirements 80, 81: Standalone Phase 2 decision must identically match Phase 3 replay decision."""

    def test_standalone_phase2_decision_matches_replay_engine_decision(self) -> None:
        start = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)
        frames = _build_synthetic_dataset(start, m15_count=1200)
        strategy = TrendPullbackV1(settings=STRAT_SETTINGS)

        step_m15 = timedelta(minutes=15)
        # Moments after 10 days of warm-up
        test_moments = [
            start + timedelta(days=10, hours=2),
            start + timedelta(days=10, hours=4),
            start + timedelta(days=10, hours=6),
        ]

        def read_frame(name: str, _: datetime) -> pd.DataFrame:
            return frames[name].copy()

        dataset = prepare_dataset(
            symbol="EURUSD",
            timeframe="M15",
            start=test_moments[0] + step_m15,
            end=test_moments[-1] + step_m15 * 5,
            context_timeframes=("H1", "H4"),
            warmup_bars=50,
            load_bars=60,
            read_frame=read_frame,
        )

        engine = ReplayEngine(
            dataset,
            strategy_settings=STRAT_SETTINGS,
            backtest_settings=SETTINGS,
            spec=SPEC,
            strategy=strategy,
        )

        for bar_stamp in test_moments:
            moment = bar_stamp + step_m15
            needed = 60
            windowed = {
                tf: window_as_of(frames[tf], bar_stamp, needed).reset_index(drop=True)
                for tf in ("M15", "H1", "H4")
            }
            context_standalone = build_context(
                "EURUSD",
                windowed,
                STRAT_SETTINGS,
                moment,
                digits=SPEC.digits,
                point=SPEC.point,
                last_sync_completed_at=moment,
            )
            decision_standalone = strategy.evaluate(context_standalone)

            from app.backtest.models import CandleBar

            bar_match = [b for b in engine.entry_bars if b.timestamp == bar_stamp][0]
            decision_replay = engine._decide(bar_match)

            assert decision_standalone.signal_type == decision_replay.signal_type
            assert decision_standalone.score == decision_replay.score
            assert decision_standalone.direction == decision_replay.direction
            if decision_standalone.plan and decision_replay.plan:
                assert (
                    decision_standalone.plan.reference_entry
                    == decision_replay.plan.reference_entry
                )
                assert decision_standalone.plan.stop_loss == decision_replay.plan.stop_loss
                assert (
                    decision_standalone.plan.take_profit
                    == decision_replay.plan.take_profit
                )
                assert (
                    decision_standalone.plan.risk_reward
                    == decision_replay.plan.risk_reward
                )


class TestWarmupLookbackAndSufficiency:
    """Requirements 66, 67: Warm-up calculation and gate enforcement."""

    def test_warmup_lookback_is_driven_by_slowest_timeframe(self) -> None:
        delta = warmup_lookback(timeframes=("M15", "H1", "H4"), warmup_bars=300)
        assert delta == timedelta(hours=4 * 300)

    def test_insufficient_warmup_blocks_dataset_honestly(self) -> None:
        start = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)
        short_frames = _build_synthetic_dataset(start, m15_count=10)

        def read_frame(name: str, _: datetime) -> pd.DataFrame:
            return short_frames.get(name, pd.DataFrame())

        dataset = prepare_dataset(
            symbol="EURUSD",
            timeframe="M15",
            start=start + timedelta(hours=2),
            end=start + timedelta(hours=3),
            context_timeframes=("H1", "H4"),
            warmup_bars=50,
            load_bars=50,
            read_frame=read_frame,
        )
        assert dataset.blocked
        assert any("warm-up" in reason.lower() or "required" in reason.lower() for reason in dataset.block_reasons)


class TestDatabasePersistenceAndImmutability:
    """Requirements 37, 38, 82, 83: Persistence, immutability, and state tracking."""

    def test_backtest_run_and_trades_saved_immutably(self, tmp_path) -> None:
        db_path = tmp_path / "test_bt.db"
        db = Database(db_path)
        create_schema(db)
        repos = Repositories.create(db)

        start = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)
        frames = _build_synthetic_dataset(start, m15_count=1200)

        for tf, frame in frames.items():
            records = frame.to_dict("records")
            repos.candles.upsert_many("EURUSD", tf, records)

        from app.config import Config

        config = Config()
        test_strat = StrategySettings(
            ema_fast=5,
            ema_slow=10,
            ema_long=20,
            swing_lookback=2,
            history_bars=30,
        )

        service = BacktestService(config, test_strat, repos)
        run_res = service.run_backtest(
            "EURUSD",
            "M15",
            start=start + timedelta(days=10),
            end=start + timedelta(days=12),
            settings=SETTINGS,
            persist=True,
        )

        assert run_res.run_uuid
        assert repos.backtests.count() == 1

        loaded = service.get_run_result(run_res.run_uuid)
        assert loaded is not None
        assert loaded.run_uuid == run_res.run_uuid
        assert loaded.symbol == "EURUSD"
        assert loaded.timeframe == "M15"
        assert loaded.status == "COMPLETED"
        assert loaded.metrics.total_trades == run_res.metrics.total_trades
        assert loaded.metrics.net_profit == pytest.approx(run_res.metrics.net_profit, 0.001)

        run_res_2 = service.run_backtest(
            "EURUSD",
            "M15",
            start=start + timedelta(days=10),
            end=start + timedelta(days=12),
            settings=SETTINGS,
            persist=True,
        )
        assert repos.backtests.count() == 2
        assert run_res_2.run_uuid != run_res.run_uuid
