"""Trade simulation: entry, stop, target, gaps, costs and outcomes.

This module decides what happened to every signal, so it is written to be
testable with a literal list of bars and no infrastructure at all. Requirements
74 and 75 are hand-calculated cases that must pass exactly.

The rules, stated once so nothing here is implicit
--------------------------------------------------

**Entry (requirement 20).** Phase 2's *reference entry* is the close of the signal
candle. The *simulated execution price* is that reference moved against the
position by the spread and by the configured slippage. The two are recorded
separately because they are not the same number and pretending otherwise would
make an optimistic fill look like a measured one.

**Spread (requirement 28).** Charged **once, on entry, against the position**.
The OHLC series the broker publishes are bid quotes, so a BUY pays the ask
(``bid + spread``) and a SELL receives the bid directly; a round turn therefore
costs one spread, which is charged where it is actually incurred. If the setting
says no spread was available the report says so explicitly - a zero-spread
backtest is never presented as a realistic one.

**Stop and target (requirement 21).** Taken verbatim from Phase 2's risk plan.
The backtester never recomputes them, so a difference between a signal and its
outcome can never be a difference of opinion about the stop.

**The trade starts after the signal candle closes (requirement 24).** The signal
candle's own high and low are *never* examined. Its close is the decision moment
and the entry moment; the first bar that can stop the position out is the next
one.

**Same-candle stop and target (requirement 22).** OHLC data cannot say which came
first, so the conservative answer is used: the **stop** is assumed to have been
hit first. Requirement 74's third case pins this down.

**Gaps (requirements 69, 70).** When a bar *opens* beyond a level, the exit fills
at that opening price, not at the level. A bar that gaps through the stop is
therefore worse than the stop, which is what actually happens on a Sunday reopen.

**Ordering within a bar.** The opening gap is checked before the bar's range,
because a gap happens before any of that bar's trading. Then a bar touching both
levels resolves to the stop. Then a bar touching one level resolves to it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Iterable

from app.backtest.models import (
    CandleBar,
    ExitReason,
    TradeResult,
    TradeState,
)
from app.backtest.pnl import InstrumentSpec
from app.backtest.settings import SPREAD_MODEL_CANDLE, BacktestSettings
from app.signals.models import DIRECTION_LONG, DIRECTION_SHORT

#: Floating-point slack for "exactly flat". Rates are decimal, so an exact zero
#: is achievable, but accumulation can leave a residue of order 1e-12.
_BREAKEVEN_EPSILON = 1e-9


@dataclass(frozen=True, slots=True)
class EntryPlan:
    """The Phase 2 risk plan, in the exact terms the simulator needs."""

    direction: str
    reference_entry: float
    stop_loss: float
    take_profit: float
    risk_distance: float
    reward_distance: float
    risk_reward: float
    signal_score: int

    @property
    def is_long(self) -> bool:
        return self.direction == DIRECTION_LONG

    def validate(self) -> str | None:
        """Return a description of the first inconsistency, or ``None``.

        A plan that does not bracket its entry cannot be simulated, and a silent
        zero-risk trade would divide by zero in the R multiple.
        """
        if self.risk_distance <= 0:
            return f"risk distance is not positive ({self.risk_distance})"
        if self.reward_distance <= 0:
            return f"reward distance is not positive ({self.reward_distance})"
        if self.is_long:
            if not self.stop_loss < self.reference_entry < self.take_profit:
                return (
                    f"long plan is not ordered "
                    f"(stop {self.stop_loss} < entry {self.reference_entry} < "
                    f"target {self.take_profit})"
                )
        else:
            if not self.take_profit < self.reference_entry < self.stop_loss:
                return (
                    f"short plan is not ordered "
                    f"(target {self.take_profit} < entry {self.reference_entry} < "
                    f"stop {self.stop_loss})"
                )
        return None


@dataclass(frozen=True, slots=True)
class ExitFill:
    """Where and why a position ended."""

    timestamp: datetime
    price: float
    reason: ExitReason
    state: TradeState
    #: True when the fill came from an opening gap rather than from the level.
    gapped: bool = False


@dataclass(frozen=True, slots=True)
class SimulationOutcome:
    """A finished (or still open) position, priced."""

    plan: EntryPlan
    entry_price: float
    entry_timestamp: datetime
    exit: ExitFill | None
    bars_held: int
    gross_pnl: float
    commission: float
    swap: float
    slippage_cost: float
    spread_cost: float
    risk_money: float

    @property
    def exit_price(self) -> float | None:
        return None if self.exit is None else self.exit.price

    @property
    def net_pnl(self) -> float:
        """Gross PnL less the costs that are *not* already inside the fills.

        Slippage and spread moved the fill prices, so they are already reflected
        in ``gross_pnl`` and must not be subtracted again. Commission and swap are
        charged separately. The informational ``slippage_cost`` and
        ``spread_cost`` fields exist so a report can show what was paid without
        double counting it.
        """
        return self.gross_pnl - self.commission - self.swap

    @property
    def r_multiple(self) -> float:
        """Requirement 43: realised PnL over the risk that was taken.

        Uses net PnL, so a strategy that wins by less than its costs scores
        accordingly. ``risk_money`` is the account-currency value of the stop
        distance, taken from the broker's own tick value where available.
        """
        if self.risk_money <= 0:
            return 0.0
        return self.net_pnl / self.risk_money

    @property
    def result(self) -> TradeResult:
        if self.exit is None:
            return TradeResult.OPEN_AT_END
        net = self.net_pnl
        if abs(net) <= _BREAKEVEN_EPSILON:
            return TradeResult.BREAKEVEN
        return TradeResult.WIN if net > 0 else TradeResult.LOSS

    @property
    def state(self) -> TradeState:
        if self.exit is None:
            return TradeState.OPEN
        return self.exit.state


class PositionMonitor:
    """Tracks one open position bar by bar.

    Mutable by design - a position accumulates bars held - but it only ever reads
    the bars it is given, in the order it is given them, so it cannot see the
    future. Feed it the bars *after* the signal candle and nothing else.
    """

    def __init__(
        self,
        plan: EntryPlan,
        *,
        spec: InstrumentSpec,
        settings: BacktestSettings,
        lots: float,
        entry_price: float,
        entry_timestamp: datetime,
        spread_price: float,
    ) -> None:
        self.plan = plan
        self.spec = spec
        self.settings = settings
        self.lots = float(lots)
        self.entry_price = float(entry_price)
        self.entry_timestamp = entry_timestamp
        self.spread_price = float(spread_price)
        self.bars_held = 0
        self.exit: ExitFill | None = None

    # -- state -------------------------------------------------------------
    @property
    def is_open(self) -> bool:
        return self.exit is None

    @property
    def state(self) -> TradeState:
        return TradeState.OPEN if self.exit is None else self.exit.state

    # -- simulation --------------------------------------------------------
    def advance(self, bar: CandleBar) -> ExitFill | None:
        """Feed one subsequent bar.

        Returns the fill when the position ends on this bar, otherwise ``None``.
        The signal candle must never be passed in (requirement 24).
        """
        if self.exit is not None:
            return self.exit

        self.bars_held += 1
        fill = self._fill_for(bar)
        if fill is not None:
            self.exit = fill
            return fill

        limit = self.settings.max_trade_bars
        if limit and self.bars_held >= limit:
            # Force-closed at this bar's close: a deliberate, configured exit, not
            # an outcome the market produced.
            self.exit = ExitFill(
                timestamp=bar.timestamp,
                price=float(bar.close),
                reason=ExitReason.EXPIRED,
                state=TradeState.EXPIRED,
            )
        return self.exit

    def _fill_for(self, bar: CandleBar) -> ExitFill | None:
        """The exit this bar produces, if any (the ordering rules above)."""
        plan = self.plan
        stop, target = plan.stop_loss, plan.take_profit

        if plan.is_long:
            # 1. An opening gap below the stop is worse than the stop.
            if bar.open <= stop:
                return ExitFill(bar.timestamp, bar.open, ExitReason.SL_HIT, TradeState.SL_HIT, True)
            # 2. An opening gap above the target is better than the target. Real,
            #    and reported as gapped so it is never mistaken for a normal fill.
            if bar.open >= target:
                return ExitFill(bar.timestamp, bar.open, ExitReason.TP_HIT, TradeState.TP_HIT, True)
            touched_stop = bar.low <= stop
            touched_target = bar.high >= target
            if touched_stop and touched_target:
                # Requirement 22: unresolvable, so take the worse outcome.
                return ExitFill(bar.timestamp, stop, ExitReason.SL_HIT, TradeState.SL_HIT)
            if touched_stop:
                return ExitFill(bar.timestamp, stop, ExitReason.SL_HIT, TradeState.SL_HIT)
            if touched_target:
                return ExitFill(bar.timestamp, target, ExitReason.TP_HIT, TradeState.TP_HIT)
            return None

        # Short: mirrored.
        if bar.open >= stop:
            return ExitFill(bar.timestamp, bar.open, ExitReason.SL_HIT, TradeState.SL_HIT, True)
        if bar.open <= target:
            return ExitFill(bar.timestamp, bar.open, ExitReason.TP_HIT, TradeState.TP_HIT, True)
        touched_stop = bar.high >= stop
        touched_target = bar.low <= target
        if touched_stop and touched_target:
            return ExitFill(bar.timestamp, stop, ExitReason.SL_HIT, TradeState.SL_HIT)
        if touched_stop:
            return ExitFill(bar.timestamp, stop, ExitReason.SL_HIT, TradeState.SL_HIT)
        if touched_target:
            return ExitFill(bar.timestamp, target, ExitReason.TP_HIT, TradeState.TP_HIT)
        return None

    # -- pricing -----------------------------------------------------------
    def settle(self, last_price: float | None = None) -> SimulationOutcome:
        """Price the position, whether it ended or is still open.

        *last_price* is only used when the position never ended: requirement 68
        says an open position at the end of the replay is marked ``OPEN_AT_END``
        and its unrealised PnL reported separately, never counted as a win or a
        loss.
        """
        exit_fill = self.exit
        if exit_fill is None:
            exit_fill = ExitFill(
                timestamp=self.entry_timestamp,
                price=float(last_price if last_price is not None else self.entry_price),
                reason=ExitReason.END_OF_BACKTEST,
                state=TradeState.OPEN,
            )
            # Reported as unrealised: reuse the fill for arithmetic but keep the
            # position's state honest by returning None for the exit below.
            unrealised = True
        else:
            unrealised = False

        price_delta = (
            exit_fill.price - self.entry_price
            if self.plan.is_long
            else self.entry_price - exit_fill.price
        )
        gross = self.spec.money(price_delta, self.lots)
        commission = float(self.settings.commission_per_lot) * self.lots
        swap = self._swap_cost(exit_fill.timestamp)
        slippage_cost = self.spec.money(
            self.spec.price_of_points(self.settings.slippage_points), self.lots
        )
        spread_cost = self.spec.money(self.spread_price, self.lots)
        risk_money = self.spec.money(self.plan.risk_distance, self.lots)

        return SimulationOutcome(
            plan=self.plan,
            entry_price=self.entry_price,
            entry_timestamp=self.entry_timestamp,
            exit=None if unrealised else exit_fill,
            bars_held=self.bars_held,
            gross_pnl=gross,
            commission=commission,
            swap=swap,
            slippage_cost=slippage_cost,
            spread_cost=spread_cost,
            risk_money=risk_money,
        )

    def _swap_cost(self, exit_timestamp: datetime) -> float:
        """Financing charge, per night held.

        A "night" is a UTC date change while the position was open, which is the
        conventional approximation and is stated in the report. The default rate
        is zero, and the report says swap was not modelled rather than implying it
        was.
        """
        rate = float(self.settings.swap_per_lot_per_night)
        if rate == 0:
            return 0.0
        nights = max(0, (exit_timestamp.date() - self.entry_timestamp.date()).days)
        return abs(rate) * self.lots * nights


def entry_fill_price(
    plan: EntryPlan,
    *,
    spec: InstrumentSpec,
    settings: BacktestSettings,
    spread_points: float,
) -> tuple[float, float]:
    """The simulated execution price and the spread charged, in price units.

    Returns ``(entry_price, spread_price)``. Both costs move against the
    position, never in its favour - an assumption that flatters a strategy is the
    one assumption a backtest must not make.
    """
    spread_price = 0.0
    if settings.spread_model == SPREAD_MODEL_CANDLE:
        spread_price = spec.price_of_points(max(0.0, float(spread_points)))
    slippage_price = spec.price_of_points(settings.slippage_points)
    adverse = spread_price + slippage_price
    if plan.is_long:
        return plan.reference_entry + adverse, spread_price
    return plan.reference_entry - adverse, spread_price


def simulate_position(
    plan: EntryPlan,
    bars: Iterable[CandleBar],
    *,
    spec: InstrumentSpec,
    settings: BacktestSettings,
    lots: float,
    spread_points: float,
    entry_timestamp: datetime,
    last_price: float | None = None,
) -> SimulationOutcome:
    """Simulate one position over *bars* (never including the signal candle).

    A convenience wrapper around :class:`PositionMonitor` for tests and for
    single-trade reasoning; the replay drives the monitor directly so it can
    interleave open positions with new decisions.
    """
    entry_price, spread_price = entry_fill_price(
        plan, spec=spec, settings=settings, spread_points=spread_points
    )
    monitor = PositionMonitor(
        plan,
        spec=spec,
        settings=settings,
        lots=lots,
        entry_price=entry_price,
        entry_timestamp=entry_timestamp,
        spread_price=spread_price,
    )
    for bar in bars:
        monitor.advance(bar)
        if not monitor.is_open:
            break
    return monitor.settle(last_price)


def bars_from_frame(frame: object, limit: int | None = None) -> list[CandleBar]:
    """Convert a candle frame into :class:`CandleBar` values.

    A small adapter so the replay does not need to know about pandas internals,
    and so the simulator can be exercised with plain objects.
    """
    records = frame if isinstance(frame, list) else frame.to_dict("records")  # type: ignore[union-attr]
    bars = [
        CandleBar(
            timestamp=record["timestamp"],
            open=float(record["open"]),
            high=float(record["high"]),
            low=float(record["low"]),
            close=float(record["close"]),
            spread=float(record.get("spread") or 0.0),
        )
        for record in records
    ]
    return bars if limit is None else bars[:limit]


__all__ = [
    "EntryPlan",
    "ExitFill",
    "PositionMonitor",
    "SimulationOutcome",
    "bars_from_frame",
    "entry_fill_price",
    "simulate_position",
]
