"""Backtest orchestration service.

Wires data preparation, chronological replay, outcome simulation,
performance metrics, database persistence, and reporting.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from typing import Any, Mapping, Sequence
from uuid import uuid4

from app.backtest.data import (
    DatasetRequest,
    HistoricalDataset,
    config_hash,
    load_frame_from_repository,
    prepare_dataset,
)
from app.backtest.metrics import (
    by_direction,
    by_month,
    by_score_band,
    by_session,
    by_symbol,
    by_year,
    compute_metrics,
)
from app.backtest.models import (
    BacktestRunResult,
    DatasetSnapshot,
    DataQuality,
    EquityPoint,
    ExitReason,
    GroupPerformance,
    PerformanceReport,
    ReplayStatistics,
    SimulatedTrade,
    TradeResult,
    TradeState,
)
from app.backtest.pnl import InstrumentSpec, spec_from_symbol_row
from app.backtest.replay import replay_symbol
from app.backtest.settings import BacktestSettings
from app.config import Config
from app.database.repositories import Repositories
from app.errors import QuantDeckError
from app.logging_config import get_logger
from app.mt5.symbols import SymbolService
from app.services.signal_service import bars_to_load
from app.signals.settings import STRATEGY_NAME, STRATEGY_VERSION, StrategySettings
from app.signals.strategy import TrendPullbackV1
from app.timeframes import normalize_timeframe
from app.timeutils import ensure_utc, from_db, utc_now

logger = get_logger(__name__)


def build_breakdowns(
    trades: Sequence[SimulatedTrade],
) -> dict[str, Sequence[GroupPerformance]]:
    """Compute all standard performance breakdowns for reports."""
    return {
        "Monthly": by_month(trades),
        "Yearly": by_year(trades),
        "Direction": by_direction(trades),
        "Symbol": by_symbol(trades),
        "Session": by_session(trades),
        "Score": by_score_band(trades),
    }


class BacktestService:
    """Orchestrates historical backtest runs, persistence, and reporting."""

    def __init__(
        self,
        config: Config,
        strategy_settings: StrategySettings,
        repos: Repositories,
        symbol_service: SymbolService | None = None,
    ) -> None:
        self.config = config
        self.strategy_settings = strategy_settings
        self.repos = repos
        self.symbol_service = symbol_service

    def resolve_spec(
        self,
        symbol: str,
        *,
        point_value_per_lot: float = 1.0,
    ) -> InstrumentSpec:
        """Resolve instrument specification from DB or symbol service."""
        row = self.repos.symbols.get(symbol)
        if row is not None:
            return spec_from_symbol_row(
                row, symbol, point_value_per_lot=point_value_per_lot
            )

        if self.symbol_service is not None:
            try:
                res = self.symbol_service.resolve(symbol, select=False)
                if res.ok and res.details is not None:
                    d = res.details
                    return InstrumentSpec(
                        symbol=symbol,
                        digits=d.digits,
                        point=d.point,
                        tick_size=d.trade_tick_size,
                        tick_value=d.trade_tick_value,
                        volume_min=d.volume_min,
                        volume_step=d.volume_step,
                        currency_profit=d.currency_profit,
                        point_value_per_lot=point_value_per_lot,
                    )
            except Exception as exc:
                logger.debug("Failed to resolve symbol %s with terminal: %s", symbol, exc)

        return spec_from_symbol_row(
            None, symbol, point_value_per_lot=point_value_per_lot
        )

    def run_backtest(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
        *,
        settings: BacktestSettings | None = None,
        persist: bool = True,
    ) -> BacktestRunResult:
        """Run a single-symbol chronological backtest."""
        bt_settings = settings or BacktestSettings()
        norm_tf = normalize_timeframe(timeframe)
        start_utc = ensure_utc(start)
        end_utc = ensure_utc(end)

        if end_utc <= start_utc:
            raise QuantDeckError(
                f"Backtest start date ({start_utc:%Y-%m-%d}) must be before end date ({end_utc:%Y-%m-%d})."
            )

        spec = self.resolve_spec(
            symbol, point_value_per_lot=bt_settings.point_value_per_lot
        )
        context_tfs = ("H1", "H4")
        warmup_needed = self.strategy_settings.min_bars_required()
        load_needed = bars_to_load(self.strategy_settings)

        read_frame = load_frame_from_repository(self.repos, symbol, norm_tf)
        dataset = prepare_dataset(
            symbol=symbol,
            timeframe=norm_tf,
            start=start_utc,
            end=end_utc,
            context_timeframes=context_tfs,
            warmup_bars=warmup_needed,
            load_bars=load_needed,
            read_frame=read_frame,
            assume_final_bars=bt_settings.assume_final_bars,
        )

        cfg_payload = {
            "symbol": symbol,
            "timeframe": norm_tf,
            "start": start_utc.isoformat(),
            "end": end_utc.isoformat(),
            "strategy_name": STRATEGY_NAME,
            "strategy_version": STRATEGY_VERSION,
            "strategy_settings": asdict(self.strategy_settings),
            "backtest_settings": asdict(bt_settings),
        }
        cfg_hash = config_hash(cfg_payload)
        run_uuid = str(uuid4())

        if dataset.blocked:
            error_msg = "; ".join(dataset.block_reasons)
            logger.warning("Backtest blocked for %s %s: %s", symbol, norm_tf, error_msg)
            failed_result = BacktestRunResult(
                run_uuid=run_uuid,
                symbol=symbol,
                timeframe=norm_tf,
                strategy_name=STRATEGY_NAME,
                strategy_version=STRATEGY_VERSION,
                start=start_utc,
                end=end_utc,
                status="FAILED",
                metrics=PerformanceReport(
                    initial_balance=bt_settings.initial_balance,
                    final_balance=bt_settings.initial_balance,
                ),
                statistics=ReplayStatistics(),
                trades=(),
                skipped=(),
                equity=(),
                quality=tuple(dataset.quality.values()),
                notes=dataset.notes + tuple(dataset.block_reasons),
                disclosures=bt_settings.cost_disclosures(),
                wait_reasons={},
                dataset=dataset.snapshot,
                instrument=spec.describe(),
                config_hash=cfg_hash,
                commitment_hash=cfg_hash,
                replay_seconds=0.0,
                created_at=utc_now(),
                initial_balance=bt_settings.initial_balance,
                lot_size=bt_settings.lot_size,
                commission_per_lot=bt_settings.commission_per_lot,
                slippage_points=bt_settings.slippage_points,
                spread_model=bt_settings.spread_model,
                swap_per_model=(
                    f"{bt_settings.swap_per_lot_per_night} per lot/night"
                    if bt_settings.swap_per_lot_per_night
                    else "none"
                ),
            )
            if persist:
                try:
                    self.repos.backtests.save_run_result(failed_result)
                except Exception as save_err:
                    logger.error("Failed to save blocked backtest run: %s", save_err)
            return failed_result

        logger.info(
            "Starting replay for %s %s (%s -> %s UTC, %d decisions)",
            symbol,
            norm_tf,
            start_utc.strftime("%Y-%m-%d"),
            end_utc.strftime("%Y-%m-%d"),
            len(dataset.decisions),
        )

        replay_res = replay_symbol(
            dataset,
            strategy_settings=self.strategy_settings,
            backtest_settings=bt_settings,
            spec=spec,
        )

        total_commission = sum(t.commission for t in replay_res.trades)
        total_swap = sum(t.swap for t in replay_res.trades)

        metrics = compute_metrics(
            replay_res.trades,
            initial_balance=bt_settings.initial_balance,
            final_equity=replay_res.final_balance,
            peak_equity=replay_res.peak_equity,
            maximum_drawdown=replay_res.maximum_drawdown,
            maximum_drawdown_percentage=replay_res.maximum_drawdown_percentage,
            unrealized_pnl=replay_res.unrealized_pnl,
            total_commission=total_commission,
            total_swap=total_swap,
        )

        run_result = BacktestRunResult(
            run_uuid=run_uuid,
            symbol=symbol,
            timeframe=norm_tf,
            strategy_name=STRATEGY_NAME,
            strategy_version=STRATEGY_VERSION,
            start=start_utc,
            end=end_utc,
            status="COMPLETED",
            metrics=metrics,
            statistics=replay_res.statistics,
            trades=replay_res.trades,
            skipped=replay_res.skipped,
            equity=replay_res.equity,
            quality=tuple(dataset.quality.values()),
            notes=dataset.notes,
            disclosures=bt_settings.cost_disclosures(),
            wait_reasons=replay_res.wait_reasons,
            dataset=dataset.snapshot,
            instrument=spec.describe(),
            config_hash=cfg_hash,
            commitment_hash=cfg_hash,
            replay_seconds=replay_res.replay_seconds,
            created_at=utc_now(),
            initial_balance=bt_settings.initial_balance,
            lot_size=bt_settings.lot_size,
            commission_per_lot=bt_settings.commission_per_lot,
            slippage_points=bt_settings.slippage_points,
            spread_model=bt_settings.spread_model,
            swap_per_model=(
                f"{bt_settings.swap_per_lot_per_night} per lot/night"
                if bt_settings.swap_per_lot_per_night
                else "none"
            ),
        )

        if persist:
            self.repos.backtests.save_run_result(run_result)

        return run_result

    def get_run_result(self, run_uuid: str) -> BacktestRunResult | None:
        """Reconstruct a complete BacktestRunResult from the database."""
        row = self.repos.backtests.find_run(run_uuid)
        if row is None:
            return None

        run_id = int(row["id"])
        trade_rows = self.repos.backtests.run_trades(run_id)
        equity_rows = self.repos.backtests.run_equity(run_id)

        trades: list[SimulatedTrade] = []
        for tr in trade_rows:
            try:
                res_val = TradeResult(tr["result"])
            except ValueError:
                res_val = TradeResult.BREAKEVEN
            try:
                st_val = TradeState(tr["state"])
            except ValueError:
                st_val = TradeState.OPEN
            ex_reason = ExitReason(tr["exit_reason"]) if tr["exit_reason"] else None

            ctx_snap: dict[str, Any] = {}
            if tr["context_json"]:
                try:
                    ctx_snap = json.loads(tr["context_json"])
                except Exception:
                    pass

            trades.append(
                SimulatedTrade(
                    symbol=tr["symbol"],
                    timeframe=tr["timeframe"],
                    strategy_name=tr["strategy_name"],
                    strategy_version=tr["strategy_version"],
                    signal_timestamp=from_db(tr["signal_timestamp"]),
                    entry_timestamp=from_db(tr["entry_timestamp"]),
                    exit_timestamp=from_db(tr["exit_timestamp"]) if tr["exit_timestamp"] else None,
                    direction=tr["direction"],
                    state=st_val,
                    result=res_val,
                    exit_reason=ex_reason,
                    reference_entry=float(tr["reference_entry_price"] or tr["entry_price"]),
                    entry_price=float(tr["entry_price"]),
                    stop_loss=float(tr["stop_loss"]),
                    take_profit=float(tr["take_profit"]),
                    exit_price=float(tr["exit_price"]) if tr["exit_price"] is not None else None,
                    lot_size=float(tr["lot_size"]),
                    risk_distance=float(tr["risk_distance"]),
                    reward_distance=float(tr["reward_distance"]),
                    risk_reward=float(tr["risk_reward"]) if tr["risk_reward"] is not None else 0.0,
                    gross_pnl=float(tr["gross_pnl"]),
                    commission=float(tr["commission"]),
                    swap=float(tr["swap"]),
                    slippage_cost=float(tr["slippage_cost"]),
                    spread_cost=float(tr["spread_cost"]),
                    net_pnl=float(tr["net_pnl"]),
                    r_multiple=float(tr["r_multiple"]),
                    bars_held=int(tr["bars_held"]),
                    duration_seconds=float(tr["duration_seconds"]),
                    signal_score=int(tr["signal_score"]) if tr["signal_score"] is not None else 0,
                    gapped=bool(tr["gapped"]),
                    context_snapshot=ctx_snap,
                )
            )

        equity: list[EquityPoint] = []
        for eq in equity_rows:
            equity.append(
                EquityPoint(
                    timestamp=from_db(eq["timestamp"]),
                    balance=float(eq["balance"]),
                    equity=float(eq["equity"]),
                    open_pnl=float(eq["open_pnl"]),
                    drawdown=float(eq["drawdown"]),
                    drawdown_percentage=float(eq["drawdown_percentage"]),
                )
            )

        wins = [t for t in trades if t.result == TradeResult.WIN]
        losses = [t for t in trades if t.result == TradeResult.LOSS]
        break_even = [t for t in trades if t.result == TradeResult.BREAKEVEN]
        durations = [t.duration_seconds for t in trades if t.result in (TradeResult.WIN, TradeResult.LOSS, TradeResult.BREAKEVEN)]
        r_vals = [t.r_multiple for t in trades if t.result in (TradeResult.WIN, TradeResult.LOSS, TradeResult.BREAKEVEN)]

        notes = tuple(json.loads(row["notes"] or "[]"))
        disclosures = tuple(json.loads(row["disclosures"] or "[]"))
        wait_reasons = json.loads(row["wait_reasons"] or "{}")

        metrics = PerformanceReport(
            total_trades=int(row["trades_closed"]),
            winning_trades=len(wins),
            losing_trades=len(losses),
            break_even_trades=len(break_even),
            win_rate=float(row["win_rate"]) if row["win_rate"] is not None else None,
            loss_rate=(len(losses) / int(row["trades_closed"])) if int(row["trades_closed"]) else None,
            gross_profit=sum(t.net_pnl for t in wins),
            gross_loss=abs(sum(t.net_pnl for t in losses)),
            net_profit=float(row["net_profit"]) if row["net_profit"] is not None else 0.0,
            profit_factor=float(row["profit_factor"]) if row["profit_factor"] is not None else None,
            profit_factor_undefined=bool(row["profit_factor_undefined"]),
            average_win=(sum(t.net_pnl for t in wins) / len(wins)) if wins else None,
            average_loss=(abs(sum(t.net_pnl for t in losses)) / len(losses)) if losses else None,
            expectancy=float(row["expectancy"]) if row["expectancy"] is not None else None,
            expectancy_r=float(row["expectancy_r"]) if row["expectancy_r"] is not None else None,
            maximum_drawdown=float(row["max_drawdown"] or 0.0),
            maximum_drawdown_percentage=float(row["max_drawdown_percentage"] or 0.0),
            largest_win=max((t.net_pnl for t in wins), default=None),
            largest_loss=min((t.net_pnl for t in losses), default=None),
            average_r=(sum(r_vals) / len(r_vals)) if r_vals else None,
            median_r=None,
            average_duration_seconds=(sum(durations) / len(durations)) if durations else None,
            longest_winning_streak=int(row["longest_winning_streak"]),
            longest_losing_streak=int(row["longest_losing_streak"]),
            initial_balance=float(row["initial_balance"]),
            final_balance=float(row["final_balance"] or row["initial_balance"]),
            return_percentage=(
                ((float(row["final_balance"]) - float(row["initial_balance"])) / float(row["initial_balance"]) * 100.0)
                if row["final_balance"] is not None and row["initial_balance"] > 0
                else None
            ),
            peak_equity=float(row["peak_equity"] or row["initial_balance"]),
            unrealized_pnl=float(row["unrealized_pnl"] or 0.0),
            total_commission=sum(t.commission for t in trades),
            total_swap=sum(t.swap for t in trades),
        )

        statistics = ReplayStatistics(
            decisions=int(row["decisions"]),
            buy_signals=int(row["buy_signals"]),
            sell_signals=int(row["sell_signals"]),
            wait_signals=int(row["wait_signals"]),
            trades_opened=int(row["trades_opened"]),
            trades_closed=int(row["trades_closed"]),
            trades_open_at_end=int(row["trades_open_at_end"]),
            skipped_signals=int(row["skipped_signals"]),
            first_decision=from_db(row["start_date"]),
            last_decision=from_db(row["end_date"]),
        )

        dataset = DatasetSnapshot(
            symbol=row["symbol"],
            timeframe=row["timeframe"],
            first_timestamp=from_db(row["start_date"]),
            last_timestamp=from_db(row["end_date"]),
            candle_count=int(row["dataset_candles"]),
            hash=str(row["dataset_hash"] or ""),
        )

        return BacktestRunResult(
            run_uuid=str(row["uuid"]),
            symbol=str(row["symbol"]),
            timeframe=str(row["timeframe"]),
            strategy_name=str(row["strategy_name"]),
            strategy_version=str(row["strategy_version"]),
            start=from_db(row["start_date"]),
            end=from_db(row["end_date"]),
            status=str(row["status"]),
            metrics=metrics,
            statistics=statistics,
            trades=tuple(trades),
            skipped=(),
            equity=tuple(equity),
            quality=(),
            notes=notes,
            disclosures=disclosures,
            wait_reasons=wait_reasons,
            dataset=dataset,
            instrument=f"{row['symbol']}: reconstructed from database record",
            config_hash=str(row["config_hash"]),
            commitment_hash=str(row["config_hash"]),
            replay_seconds=float(row["replay_seconds"] or 0.0),
            created_at=from_db(row["created_at"]),
            initial_balance=float(row["initial_balance"]),
            lot_size=float(row["lot_size"]),
            commission_per_lot=float(row["commission_per_lot"]),
            slippage_points=float(row["slippage_points"]),
            spread_model=str(row["spread_model"]),
            swap_per_model=str(row["swap_model"]),
        )


__all__ = ["BacktestService", "build_breakdowns"]
