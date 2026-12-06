"""Signal outcome tracking and subsequent market evaluation (Phase 4 Sections 7 & 8).

Reuses Phase 3 trade execution simulation rules verbatim:
- Entry fills at close of signal candle (with spread/slippage applied adversely).
- The signal candle itself is strictly excluded from subsequent price path simulation.
- Conservative order resolution: if SL and TP are both touched in the same candle,
  SL is assumed to have been hit first.
- Opening gaps through levels execute at bar open.
- Unresolved signals with insufficient subsequent data remain OPEN_FOR_EVALUATION
  and are NEVER labeled as losses.
- Signals reaching the evaluation horizon without hitting SL or TP are marked EXPIRED.
"""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

from app.backtest.execution import (
    EntryPlan,
    PositionMonitor,
    entry_fill_price,
)
from app.backtest.models import CandleBar, ExitReason, TradeState
from app.backtest.pnl import InstrumentSpec, spec_from_symbol_row
from app.backtest.settings import BacktestSettings
from app.learning.models import OutcomeStatus, SignalOutcome
from app.timeutils import utc_now

OUTCOME_MODEL_VERSION = "1.0.0"
DEFAULT_HORIZON_BARS = 24


def evaluate_signal_outcome(
    *,
    signal_uuid: str,
    direction: str,
    reference_entry: float,
    stop_loss: float,
    take_profit: float,
    signal_score: int,
    entry_timestamp: datetime,
    subsequent_bars: Sequence[CandleBar],
    horizon_bars: int = DEFAULT_HORIZON_BARS,
    spec: InstrumentSpec | None = None,
    settings: BacktestSettings | None = None,
    spread_points: float = 0.0,
    evaluated_at: datetime | None = None,
    outcome_model_version: str = OUTCOME_MODEL_VERSION,
) -> SignalOutcome:
    """Evaluate a historical signal's outcome against subsequent candles.

    The caller must ensure `subsequent_bars` contains strictly candles
    occurring AFTER the signal candle.
    """
    eval_time = evaluated_at or utc_now()
    instrument_spec = spec or spec_from_symbol_row(None, "EURUSD")
    bt_settings = settings or BacktestSettings(
        max_trade_bars=horizon_bars,
        spread_model="candle",
        slippage_points=0.0,
    )
    # Ensure settings trade limit matches horizon
    bt_settings = BacktestSettings(
        max_trade_bars=horizon_bars,
        spread_model=bt_settings.spread_model,
        slippage_points=bt_settings.slippage_points,
        commission_per_lot=bt_settings.commission_per_lot,
        swap_per_lot_per_night=bt_settings.swap_per_lot_per_night,
    )

    risk_dist = abs(reference_entry - stop_loss)
    reward_dist = abs(take_profit - reference_entry)
    rr = reward_dist / risk_dist if risk_dist > 0 else 0.0

    plan = EntryPlan(
        direction=direction,
        reference_entry=reference_entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        risk_distance=risk_dist,
        reward_distance=reward_dist,
        risk_reward=rr,
        signal_score=signal_score,
    )

    validation_err = plan.validate()
    if validation_err is not None:
        return SignalOutcome(
            signal_uuid=signal_uuid,
            status=OutcomeStatus.INVALID_DATA,
            entry_price=None,
            exit_price=None,
            exit_timestamp=None,
            exit_reason=validation_err,
            horizon_bars=horizon_bars,
            bars_held=0,
            gross_pnl=None,
            net_pnl=None,
            r_multiple=None,
            outcome_model_version=outcome_model_version,
            evaluated_at=eval_time,
        )

    entry_price, spread_price = entry_fill_price(
        plan, spec=instrument_spec, settings=bt_settings, spread_points=spread_points
    )

    monitor = PositionMonitor(
        plan,
        spec=instrument_spec,
        settings=bt_settings,
        lots=1.0,
        entry_price=entry_price,
        entry_timestamp=entry_timestamp,
        spread_price=spread_price,
    )

    for bar in subsequent_bars:
        monitor.advance(bar)
        if not monitor.is_open:
            break

    if monitor.is_open:
        # Not yet hit SL or TP, and fewer bars than horizon
        return SignalOutcome(
            signal_uuid=signal_uuid,
            status=OutcomeStatus.OPEN_FOR_EVALUATION,
            entry_price=entry_price,
            exit_price=None,
            exit_timestamp=None,
            exit_reason=None,
            horizon_bars=horizon_bars,
            bars_held=monitor.bars_held,
            gross_pnl=None,
            net_pnl=None,
            r_multiple=None,
            outcome_model_version=outcome_model_version,
            evaluated_at=eval_time,
        )

    # Position ended either via SL, TP, or EXPIRED at horizon
    sim_outcome = monitor.settle()
    exit_fill = sim_outcome.exit
    assert exit_fill is not None

    if exit_fill.state == TradeState.TP_HIT:
        status = OutcomeStatus.WIN
    elif exit_fill.state == TradeState.SL_HIT:
        status = OutcomeStatus.LOSS
    elif exit_fill.state == TradeState.EXPIRED:
        status = OutcomeStatus.EXPIRED
    else:
        status = OutcomeStatus.EXPIRED

    return SignalOutcome(
        signal_uuid=signal_uuid,
        status=status,
        entry_price=sim_outcome.entry_price,
        exit_price=sim_outcome.exit_price,
        exit_timestamp=exit_fill.timestamp,
        exit_reason=exit_fill.reason.value,
        horizon_bars=horizon_bars,
        bars_held=sim_outcome.bars_held,
        gross_pnl=sim_outcome.gross_pnl,
        net_pnl=sim_outcome.net_pnl,
        r_multiple=sim_outcome.r_multiple,
        outcome_model_version=outcome_model_version,
        evaluated_at=eval_time,
    )
