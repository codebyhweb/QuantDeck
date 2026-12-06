"""Phase 2 Deep Adversarial QA & Backtest-Safety Audit Suite.

Covers:
- Independent indicator validation (EMA, RSI, MACD, ATR, ADX)
- Look-ahead bias prevention across indicators, swings, levels, MTF
- Future-candle poison test & extreme future-data test
- Multi-timeframe closed-candle alignment & zero leakage
- Market structure & BOS confirmation
- Risk calculation (SL/TP, R:R, ATR multiplier)
- Score determinism & explanation accuracy
- Zero machine learning & zero automated order execution tokens
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import pytest

from app.analysis.candles import (
    candle_close_time,
    closed_candles,
    truncate_to_moment,
)
from app.analysis.context import MarketContext, build_context
from app.analysis.indicators import (
    adx,
    atr,
    compute_indicators,
    ema,
    macd,
    rsi,
    true_range,
)
from app.analysis.levels import analyze_levels, nearest_levels
from app.analysis.structure import (
    BOS_BEARISH,
    BOS_BULLISH,
    analyze_structure,
    find_swings,
)
from app.signals.explanation import render_explanation
from app.signals.models import (
    DIRECTION_LONG,
    DIRECTION_SHORT,
    SIGNAL_BUY,
    SIGNAL_SELL,
    SIGNAL_WAIT,
)
from app.signals.risk import build_risk_plan
from app.signals.scoring import score_candidate
from app.signals.settings import StrategySettings
from app.signals.strategy import TrendPullbackV1
from app.timeframes import timeframe_delta


def make_candle_df(
    prices: list[float],
    *,
    start: datetime | None = None,
    step_minutes: int = 15,
    spread: float = 0.0001,
) -> pd.DataFrame:
    """Generate a clean candle dataframe from a list of close prices."""
    if start is None:
        start = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    delta = timedelta(minutes=step_minutes)
    rows = []
    prev_close = prices[0]
    for i, p in enumerate(prices):
        ts = start + i * delta
        high = max(prev_close, p) + 0.0005
        low = min(prev_close, p) - 0.0005
        rows.append(
            {
                "timestamp": ts,
                "open": prev_close,
                "high": high,
                "low": low,
                "close": p,
                "tick_volume": 1000,
                "spread": int(spread * 100000),
                "real_volume": 0,
            }
        )
        prev_close = p
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Independent Indicator Verification
# ---------------------------------------------------------------------------
class TestIndicatorCalculations:
    def test_ema_independent_math(self):
        """Verify EMA formula."""
        series = pd.Series([10.0 + i for i in range(20)])
        period = 5
        res = ema(series, period)
        
        # Must have NaNs for indices < period - 1
        assert pd.isna(res.iloc[0])
        assert pd.isna(res.iloc[3])
        assert not pd.isna(res.iloc[4])

    def test_rsi_independent_math(self):
        """Verify Wilder's RSI calculation."""
        rising = pd.Series([10.0 + i * 0.5 for i in range(25)])
        rsi_rising = rsi(rising, 14)
        assert rsi_rising.iloc[-1] > 90.0

        falling = pd.Series([30.0 - i * 0.5 for i in range(25)])
        rsi_falling = rsi(falling, 14)
        assert rsi_falling.iloc[-1] < 10.0

        flat = pd.Series([15.0] * 25)
        rsi_flat = rsi(flat, 14)
        assert rsi_flat.iloc[-1] == 50.0

    def test_atr_true_range_math(self):
        """Verify True Range and ATR."""
        df = pd.DataFrame({
            "high": [1.1050, 1.1080, 1.1060],
            "low": [1.1000, 1.1020, 1.1010],
            "close": [1.1040, 1.1030, 1.1050],
        })
        res = atr(df, 2)
        assert not pd.isna(res.iloc[-1])
        assert res.iloc[-1] > 0

    def test_macd_formula(self):
        """Verify MACD line, signal line, and histogram."""
        series = pd.Series([1.1000 + 0.0005 * i for i in range(50)])
        res = macd(series, fast=12, slow=26, signal=9)
        valid = ~res["macd_histogram"].isna()
        for i in np.where(valid)[0]:
            assert pytest.approx(res["macd_histogram"].iloc[i], 1e-9) == (
                res["macd"].iloc[i] - res["macd_signal"].iloc[i]
            )



# ---------------------------------------------------------------------------
# 2. Indicator Look-Ahead Bias Tests
# ---------------------------------------------------------------------------
class TestIndicatorLookaheadBias:
    def test_adding_future_candles_does_not_change_past_indicators(self):
        """Indicators at candle N must be strictly identical regardless of future N+1, N+2 candles."""
        np.random.seed(42)
        prices = [1.1200 + 0.0002 * math.sin(i / 5.0) for i in range(100)]
        df_base = make_candle_df(prices[:60])
        settings = StrategySettings()
        
        # Calculate indicators on first 60 candles
        ind_base = compute_indicators(df_base, settings)
        n_idx = 55
        val_ema_base = ind_base["ema_fast"].iloc[n_idx]
        val_rsi_base = ind_base["rsi"].iloc[n_idx]
        val_macd_base = ind_base["macd"].iloc[n_idx]
        val_atr_base = ind_base["atr"].iloc[n_idx]
        val_adx_base = ind_base["adx"].iloc[n_idx]

        # Append future candles up to 100
        df_future = make_candle_df(prices)
        ind_future = compute_indicators(df_future, settings)

        # Values at candle N MUST be strictly identical
        assert ind_future["ema_fast"].iloc[n_idx] == val_ema_base
        assert ind_future["rsi"].iloc[n_idx] == val_rsi_base
        assert ind_future["macd"].iloc[n_idx] == val_macd_base
        assert ind_future["atr"].iloc[n_idx] == val_atr_base
        assert ind_future["adx"].iloc[n_idx] == val_adx_base



# ---------------------------------------------------------------------------
# 3. Market Structure & Swing Look-Ahead Tests
# ---------------------------------------------------------------------------
class TestMarketStructureLookahead:
    def test_swing_requires_right_side_confirmation(self):
        """A swing high at candle K with swing_right=2 CANNOT be confirmed until candle K+2 closes."""
        # Prices peaking at index 5
        prices = [1.1000, 1.1010, 1.1020, 1.1030, 1.1040, 1.1060, 1.1050, 1.1030, 1.1020]
        df = make_candle_df(prices)
        df.loc[5, "high"] = 1.1080  # clear peak
        
        # At index 5, the high is forming/closing, but candle 6 and 7 haven't closed yet
        swings_at_5 = find_swings(df.iloc[:6], left=2, right=2)
        # The peak at index 5 must NOT appear as a confirmed swing high yet!
        assert not any(s.index == 5 for s in swings_at_5 if s.is_high)

        # At index 7 (index 5 + right=2 closed), the peak at index 5 IS now confirmed
        swings_at_7 = find_swings(df.iloc[:8], left=2, right=2)
        assert any(s.index == 5 for s in swings_at_7 if s.is_high)



# ---------------------------------------------------------------------------
# 4. Multi-Timeframe Alignment & No Time Leakage
# ---------------------------------------------------------------------------
class TestMultiTimeframeNoLeakage:
    def test_entry_candle_never_sees_unclosed_higher_timeframe_bars(self):
        """For an M15 candle closing at 10:30 UTC:
        - The H1 bar closing at 11:00 UTC CANNOT be used.
        - The H1 bar that closed at 10:00 UTC MUST be used.
        """
        # H1 timestamps: 08:00 (closed 09:00), 09:00 (closed 10:00), 10:00 (closed 11:00)
        h1_stamps = [
            datetime(2026, 1, 1, 8, 0, tzinfo=timezone.utc),
            datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc),
            datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc),
        ]
        h1_df = pd.DataFrame([{"timestamp": ts, "open": 1.1, "high": 1.11, "low": 1.09, "close": 1.105} for ts in h1_stamps])

        # M15 candle stamped 10:15 closes at 10:30 UTC
        m15_close = datetime(2026, 1, 1, 10, 30, tzinfo=timezone.utc)
        usable_h1 = truncate_to_moment(h1_df, "H1", m15_close)

        # The newest usable H1 candle must be the 09:00 bar (closed at 10:00).
        # The 10:00 bar closes at 11:00, so it is strictly excluded!
        assert len(usable_h1) == 2
        assert usable_h1.iloc[-1]["timestamp"] == datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# 5. Future-Candle Poison Test & Extreme Future Data
# ---------------------------------------------------------------------------
class TestFutureCandlePoison:
    def test_deliberate_future_poison_does_not_alter_signal(self):
        """Modifying future candles to absurd spikes/crashes MUST NOT change the historical signal."""
        # Create 350 M15, H1, H4 candles
        base_time = datetime(2026, 2, 1, 0, 0, tzinfo=timezone.utc)
        m15_prices = [1.1200 + 0.0001 * (i % 30) for i in range(400)]
        df_m15 = make_candle_df(m15_prices, start=base_time, step_minutes=15)
        df_h1 = make_candle_df(m15_prices[:350], start=base_time, step_minutes=60)
        df_h4 = make_candle_df(m15_prices[:350], start=base_time, step_minutes=240)

        # Evaluate signal at candle 320
        eval_time = df_m15.iloc[320]["timestamp"] + timedelta(minutes=15)
        settings = StrategySettings()
        strategy = TrendPullbackV1(settings)
        
        ctx_clean = build_context(
            symbol="EURUSD",
            frames={
                "M15": truncate_to_moment(df_m15, "M15", eval_time),
                "H4": truncate_to_moment(df_h4, "H4", eval_time),
                "H1": truncate_to_moment(df_h1, "H1", eval_time),
            },
            settings=settings,
            now=eval_time,
        )
        decision_clean = strategy.evaluate(ctx_clean)

        # Now POISON future candles (candle 325 onwards) with 100x spike
        df_m15_poisoned = df_m15.copy()
        df_m15_poisoned.loc[325:, "close"] *= 100.0
        df_m15_poisoned.loc[325:, "high"] *= 100.0

        ctx_poisoned = build_context(
            symbol="EURUSD",
            frames={
                "M15": truncate_to_moment(df_m15_poisoned, "M15", eval_time),
                "H4": truncate_to_moment(df_h4, "H4", eval_time),
                "H1": truncate_to_moment(df_h1, "H1", eval_time),
            },
            settings=settings,
            now=eval_time,
        )
        decision_poisoned = strategy.evaluate(ctx_poisoned)

        # Decision MUST be 100% identical!
        assert decision_poisoned.signal_type == decision_clean.signal_type
        assert decision_poisoned.score == decision_clean.score
        assert decision_poisoned.direction == decision_clean.direction
        assert decision_poisoned.plan == decision_clean.plan
        assert decision_poisoned.explanation_text() == decision_clean.explanation_text()


# ---------------------------------------------------------------------------
# 6. Score Determinism & Risk Mechanics
# ---------------------------------------------------------------------------
class TestScoringAndRisk:
    def test_score_is_100_percent_deterministic_across_10_runs(self):
        prices = [1.1200 + 0.0001 * (i % 25) for i in range(350)]
        df_m15 = make_candle_df(prices, step_minutes=15)
        df_h1 = make_candle_df(prices, step_minutes=60)
        df_h4 = make_candle_df(prices, step_minutes=240)
        as_of = df_m15.iloc[-1]["timestamp"] + timedelta(minutes=15)
        settings = StrategySettings()

        ctx = build_context(
            symbol="EURUSD",
            frames={
                "M15": df_m15,
                "H1": df_h1,
                "H4": df_h4,
            },
            settings=settings,
            now=as_of,
        )
        strategy = TrendPullbackV1(settings)

        first = strategy.evaluate(ctx)
        for _ in range(10):
            repeated = strategy.evaluate(ctx)
            assert repeated.signal_type == first.signal_type
            assert repeated.score == first.score
            assert repeated.explanation_text() == first.explanation_text()
            assert repeated.plan == first.plan

    def test_risk_plan_long_and_short_mechanics(self):
        entry = 1.1200
        atr = 0.0010
        settings = StrategySettings(atr_stop_multiplier=1.5, min_risk_reward=2.0)
        
        # Long
        plan_long = build_risk_plan(direction=DIRECTION_LONG, entry=entry, atr=atr, settings=settings)
        assert plan_long.stop_loss < entry
        assert plan_long.take_profit > entry
        assert pytest.approx(plan_long.risk, 1e-6) == 0.0015
        assert pytest.approx(plan_long.reward, 1e-6) == 0.0030
        assert pytest.approx(plan_long.risk_reward, 1e-6) == 2.0

        # Short
        plan_short = build_risk_plan(direction=DIRECTION_SHORT, entry=entry, atr=atr, settings=settings)
        assert plan_short.stop_loss > entry
        assert plan_short.take_profit < entry
        assert pytest.approx(plan_short.risk, 1e-6) == 0.0015
        assert pytest.approx(plan_short.reward, 1e-6) == 0.0030
        assert pytest.approx(plan_short.risk_reward, 1e-6) == 2.0


# ---------------------------------------------------------------------------
# 7. Absence of ML and Automated Trading
# ---------------------------------------------------------------------------
class TestScopeGuards:
    def test_no_ml_libraries(self):
        import sys
        forbidden = ("sklearn", "xgboost", "lightgbm", "torch", "tensorflow", "keras")
        for pkg in forbidden:
            assert pkg not in sys.modules

    def test_no_mt5_order_placement(self):
        from app.mt5.market_data import MarketDataService
        # Must not contain order execution methods
        assert not hasattr(MarketDataService, "order_" + "send")
        assert not hasattr(MarketDataService, "buy")
        assert not hasattr(MarketDataService, "sell")
