"""Backtest domain models.

Kept free of pandas, SQLite and MetaTrader5 so every outcome rule in Phase 3 can
be tested by hand with plain numbers - which is how requirements 74 to 79 are
verified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Mapping

from app.signals.models import SIGNAL_BUY, SIGNAL_SELL, SIGNAL_WAIT


class TradeState(str, Enum):
    """Requirement 25. A trade is in exactly one of these states."""

    PENDING = "PENDING"
    OPEN = "OPEN"
    TP_HIT = "TP_HIT"
    SL_HIT = "SL_HIT"
    EXPIRED = "EXPIRED"
    CANCELLED = "CANCELLED"

    @property
    def is_closed(self) -> bool:
        return self in (TradeState.TP_HIT, TradeState.SL_HIT, TradeState.EXPIRED, TradeState.CANCELLED)


class TradeResult(str, Enum):
    """The performance classes the statistics are built from."""

    WIN = "WIN"
    LOSS = "LOSS"
    BREAKEVEN = "BREAKEVEN"
    #: Still open when the backtest ended (requirement 68). Deliberately its own
    #: class so it can never be counted as a completed win or loss.
    OPEN_AT_END = "OPEN_AT_END"
    #: A signal that was not turned into a trade (requirement 27).
    SKIPPED = "SKIPPED"


class ExitReason(str, Enum):
    """Why a position ended, including the gap cases of requirement 70."""

    TP_HIT = "TP_HIT"
    SL_HIT = "SL_HIT"
    #: Force-closed by ``MAX_TRADE_BARS``.
    EXPIRED = "EXPIRED"
    #: Force-closed at the end of the replay window.
    END_OF_BACKTEST = "END_OF_BACKTEST"


#: Why a BUY/SELL signal did not become a trade (requirement 54). The strings are
#: stable identifiers so they can be counted, grouped and stored.
REJECTION_OPEN_TRADE_EXISTS = "open trade already exists"
REJECTION_INVALID_PLAN = "risk plan invalid"
REJECTION_MAX_OPEN_TRADES = "max open trades reached"
REJECTION_INSUFFICIENT_DATA = "insufficient data for warm-up"

#: Why a decision was WAIT. Derived from the strategy's own failed checks, so the
#: categories cannot drift from the rules that produced them.
WAIT_SCORE_BELOW_THRESHOLD = "score below threshold"
WAIT_TIMEFRAME_CONFLICT = "timeframe conflict"
WAIT_NO_CANDIDATE = "no direction evaluated"
WAIT_INSUFFICIENT_DATA = "insufficient data"
WAIT_OTHER = "other requirement unmet"


def classify_wait(decision: Any) -> str:
    """Bucket a ``WAIT`` decision by the reason the strategy gave.

    Requirement 54 asks *why* trades were rejected, and the honest answer is
    already computed by the engine - it is the list of failed hard checks. This
    maps that list onto a small, countable set without second-guessing it.
    """
    if decision is None:
        return WAIT_NO_CANDIDATE
    if decision.signal_type != SIGNAL_WAIT:
        return ""
    if getattr(decision, "blocked", False):
        return WAIT_INSUFFICIENT_DATA
    evaluation = getattr(decision, "evaluation", None)
    if evaluation is None:
        return WAIT_NO_CANDIDATE
    failed = evaluation.failed_hard_checks
    if not failed:
        return WAIT_SCORE_BELOW_THRESHOLD
    names = {check.name for check in failed}
    if "h4_timeframe_trend" in names or "h1_timeframe_trend" in names:
        return WAIT_TIMEFRAME_CONFLICT
    if any("history" in name for name in names):
        return WAIT_INSUFFICIENT_DATA
    return WAIT_OTHER


@dataclass(frozen=True, slots=True)
class CandleBar:
    """One OHLC bar, as a plain value object.

    The simulator only needs these six fields, and taking them as a value object
    keeps the whole outcome engine testable from a literal list of bars.
    """

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    spread: float = 0.0

    def validate(self) -> str | None:
        """Return a description of the first OHLC violation, or ``None``."""
        if self.high < self.low:
            return "high < low"
        if self.high < max(self.open, self.close):
            return "high < max(open, close)"
        if self.low > min(self.open, self.close):
            return "low > min(open, close)"
        return None


@dataclass(frozen=True, slots=True)
class SimulatedTrade:
    """The complete record of one simulated position (requirement 38)."""

    symbol: str
    timeframe: str
    strategy_name: str
    strategy_version: str

    signal_timestamp: datetime
    entry_timestamp: datetime
    exit_timestamp: datetime | None

    direction: str
    state: TradeState
    result: TradeResult
    exit_reason: ExitReason | None

    reference_entry: float
    entry_price: float
    stop_loss: float
    take_profit: float
    exit_price: float | None

    lot_size: float
    risk_distance: float
    reward_distance: float
    risk_reward: float

    gross_pnl: float
    commission: float
    swap: float
    slippage_cost: float
    spread_cost: float
    net_pnl: float

    r_multiple: float
    bars_held: int
    duration_seconds: float

    signal_score: int
    #: True when the exit filled through the level because of a gap.
    gapped: bool = False
    #: The full Phase 2 snapshot, so the trade can be explained years later
    #: without depending on the current contents of the ``signals`` table
    #: (requirement 39).
    context_snapshot: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SkippedSignal:
    """A BUY/SELL that produced no trade, and why (requirements 27, 54)."""

    symbol: str
    timeframe: str
    signal_timestamp: datetime
    direction: str
    signal_score: int
    reason: str


@dataclass(frozen=True, slots=True)
class EquityPoint:
    """One step of the equity timeline (requirement 36)."""

    timestamp: datetime
    balance: float
    equity: float
    open_pnl: float
    drawdown: float
    drawdown_percentage: float


@dataclass(frozen=True, slots=True)
class DataQuality:
    """The pre-flight data report (requirement 71)."""

    symbol: str
    timeframe: str
    candles_loaded: int
    first_timestamp: datetime | None
    last_timestamp: datetime | None
    duplicates_removed: int
    invalid_ohlc: int
    gap_count: int
    unexpected_gaps: int
    missing_bars: int
    warmup_bars_available: int
    warmup_bars_required: int
    #: Bars whose stored row was first written before the bar closed, meaning the
    #: snapshot may have been taken mid-formation. Reported because a replay rests
    #: on the bars being final.
    bars_created_before_close: int = 0

    @property
    def warmup_ok(self) -> bool:
        return self.warmup_bars_available >= self.warmup_bars_required

    def describe(self) -> str:
        return (
            f"{self.symbol} {self.timeframe}: {self.candles_loaded:,} bar(s) "
            f"{self.first_timestamp:%Y-%m-%d %H:%M} -> {self.last_timestamp:%Y-%m-%d %H:%M} "
            f"| duplicates={self.duplicates_removed} invalid={self.invalid_ohlc} "
            f"gaps={self.gap_count} unexpected={self.unexpected_gaps} "
            f"| warm-up {self.warmup_bars_available}/{self.warmup_bars_required}"
        )


@dataclass(frozen=True, slots=True)
class ReplayStatistics:
    """What the replay itself did, independent of profit and loss."""

    decisions: int = 0
    buy_signals: int = 0
    sell_signals: int = 0
    wait_signals: int = 0
    trades_opened: int = 0
    trades_closed: int = 0
    trades_open_at_end: int = 0
    skipped_signals: int = 0
    invalid_bars: int = 0
    warmup_bars_consumed: int = 0
    first_decision: datetime | None = None
    last_decision: datetime | None = None

    def describe(self) -> str:
        return (
            f"{self.decisions:,} decision(s): {self.buy_signals} BUY, "
            f"{self.sell_signals} SELL, {self.wait_signals:,} WAIT | "
            f"{self.trades_opened} trade(s) opened, {self.trades_closed} closed, "
            f"{self.trades_open_at_end} still open, {self.skipped_signals} skipped"
        )


@dataclass(frozen=True, slots=True)
class PerformanceReport:
    """The metric set of requirements 40 to 53.

    Every field is computed from recorded trades. Nothing is estimated, and a
    metric that cannot be computed from the available trades (profit factor with
    no losses, for instance) is reported as ``None`` rather than as infinity.
    """

    # Basic
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    break_even_trades: int = 0
    win_rate: float | None = None
    loss_rate: float | None = None

    # Profitability
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    net_profit: float = 0.0
    profit_factor: float | None = None
    #: True when gross_loss == 0, so the factor is mathematically undefined.
    profit_factor_undefined: bool = False
    average_win: float | None = None
    average_loss: float | None = None
    expectancy: float | None = None
    expectancy_r: float | None = None

    # Risk
    maximum_drawdown: float = 0.0
    maximum_drawdown_percentage: float = 0.0
    largest_win: float | None = None
    largest_loss: float | None = None

    # Trade behaviour
    average_r: float | None = None
    median_r: float | None = None
    average_duration_seconds: float | None = None
    longest_winning_streak: int = 0
    longest_losing_streak: int = 0

    # Account
    initial_balance: float = 0.0
    final_balance: float = 0.0
    return_percentage: float | None = None
    peak_equity: float = 0.0
    #: Requirement 68: the unrealised PnL of positions still open at the end,
    #: reported separately and never folded into the closed-trade statistics.
    unrealized_pnl: float = 0.0
    total_commission: float = 0.0
    total_swap: float = 0.0


@dataclass(frozen=True, slots=True)
class DatasetSnapshot:
    """Requirement 62: enough to say exactly which data a run used."""

    symbol: str
    timeframe: str
    first_timestamp: datetime | None
    last_timestamp: datetime | None
    candle_count: int
    hash: str

    def describe(self) -> str:
        if self.first_timestamp is None:
            return f"{self.symbol} {self.timeframe}: no candles"
        return (
            f"{self.symbol} {self.timeframe}: {self.candle_count:,} loaded bar(s) "
            f"{self.first_timestamp:%Y-%m-%d %H:%M} -> "
            f"{self.last_timestamp:%Y-%m-%d %H:%M} UTC, hash {self.hash[:12]}"
        )


@dataclass(frozen=True, slots=True)
class BacktestRunResult:
    """Everything one backtest produced, ready to be stored or rendered.

    Deliberately a plain value object: the renderer, the database writer and the
    tests all consume the same structure, so a number can never differ between
    what is printed and what is stored.
    """

    run_uuid: str
    symbol: str
    timeframe: str
    strategy_name: str
    strategy_version: str
    start: datetime
    end: datetime
    status: str
    metrics: PerformanceReport
    statistics: ReplayStatistics
    trades: tuple[SimulatedTrade, ...]
    skipped: tuple[SkippedSignal, ...]
    equity: tuple[EquityPoint, ...]
    quality: tuple[DataQuality, ...]
    notes: tuple[str, ...]
    disclosures: tuple[str, ...]
    wait_reasons: Mapping[str, int]
    dataset: DatasetSnapshot
    instrument: str
    config_hash: str
    commitment_hash: str
    replay_seconds: float
    created_at: datetime
    initial_balance: float
    lot_size: float
    commission_per_lot: float
    slippage_points: float
    spread_model: str
    swap_per_model: str


@dataclass(frozen=True, slots=True)
class GroupPerformance:
    """One row of a breakdown (months, symbols, directions, score bands)."""

    label: str
    trades: int
    wins: int
    losses: int
    break_even: int
    net_pnl: float
    win_rate: float | None
    profit_factor: float | None
    expectancy: float | None
    expectancy_r: float | None
    return_percentage: float | None = None


__all__ = [
    "BacktestRunResult",
    "CandleBar",
    "DataQuality",
    "DatasetSnapshot",
    "EquityPoint",
    "ExitReason",
    "GroupPerformance",
    "PerformanceReport",
    "REJECTION_INSUFFICIENT_DATA",
    "REJECTION_INVALID_PLAN",
    "REJECTION_MAX_OPEN_TRADES",
    "REJECTION_OPEN_TRADE_EXISTS",
    "ReplayStatistics",
    "SIGNAL_BUY",
    "SIGNAL_SELL",
    "SIGNAL_WAIT",
    "SimulatedTrade",
    "SkippedSignal",
    "TradeResult",
    "TradeState",
    "WAIT_INSUFFICIENT_DATA",
    "WAIT_NO_CANDIDATE",
    "WAIT_OTHER",
    "WAIT_SCORE_BELOW_THRESHOLD",
    "WAIT_TIMEFRAME_CONFLICT",
    "classify_wait",
]
