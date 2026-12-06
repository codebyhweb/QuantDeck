"""Account state and the equity timeline (requirements 35, 36, 45, 77).

Balance is realised money; equity is balance plus the unrealised PnL of anything
still open. Drawdown is measured on **equity**, not on balance, because a position
that is 40 points against you is a real drawdown even before it is closed.

The tracker is fed closed trades as they settle and marks open positions to
market on every bar, so the curve has a point per decision rather than a point
per trade. That is what makes the maximum drawdown the drawdown a trader would
actually have suffered while the trades were live.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Sequence

from app.backtest.models import EquityPoint


@dataclass(slots=True)
class EquityTracker:
    """Builds the equity curve and the drawdown statistics from it."""

    initial_balance: float
    #: Equity at the start, before any trade. Also the first peak.
    balance: float = field(init=False)
    peak_equity: float = field(init=False)
    maximum_drawdown: float = field(init=False, default=0.0)
    maximum_drawdown_percentage: float = field(init=False, default=0.0)
    _points: list[EquityPoint] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.balance = float(self.initial_balance)
        self.peak_equity = float(self.initial_balance)

    # -- recording ---------------------------------------------------------
    def mark(self, timestamp: datetime, open_pnl: float = 0.0) -> EquityPoint:
        """Record one observation of the account.

        *open_pnl* is the unrealised PnL of positions open at *timestamp*. The
        balance is not changed here - only :meth:`settle` does that - so marking
        cannot create money.
        """
        equity = self.balance + float(open_pnl)
        if equity > self.peak_equity:
            self.peak_equity = equity

        drawdown = self.peak_equity - equity
        drawdown_percentage = (drawdown / self.peak_equity * 100.0) if self.peak_equity > 0 else 0.0
        if drawdown > self.maximum_drawdown:
            self.maximum_drawdown = drawdown
            self.maximum_drawdown_percentage = drawdown_percentage

        point = EquityPoint(
            timestamp=timestamp,
            balance=self.balance,
            equity=equity,
            open_pnl=float(open_pnl),
            drawdown=drawdown,
            drawdown_percentage=drawdown_percentage,
        )
        self._points.append(point)
        return point

    def settle(self, net_pnl: float) -> float:
        """Apply a closed trade's net PnL to the balance and return it."""
        self.balance += float(net_pnl)
        return self.balance

    # -- results -----------------------------------------------------------
    @property
    def points(self) -> tuple[EquityPoint, ...]:
        return tuple(self._points)

    @property
    def final_equity(self) -> float:
        return self._points[-1].equity if self._points else self.balance

    def unrealised_at(self, timestamp: datetime, open_pnl: float) -> EquityPoint:
        """Convenience for the end-of-run mark."""
        return self.mark(timestamp, open_pnl)


def maximum_drawdown_from(pnls: Sequence[float], initial_balance: float) -> tuple[float, float]:
    """Max absolute and percentage drawdown for a bare sequence of PnL values.

    Exists so the drawdown rule itself can be verified by hand (requirement 77)
    without building a curve, a clock or a trade.
    """
    tracker = EquityTracker(initial_balance=initial_balance)
    for index, pnl in enumerate(pnls):
        tracker.settle(pnl)
        tracker.mark(_synthetic_time(index))
    return tracker.maximum_drawdown, tracker.maximum_drawdown_percentage


def _synthetic_time(index: int) -> datetime:  # pragma: no cover - ordering only
    from datetime import timedelta, timezone

    return datetime(2000, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=index)


__all__ = ["EquityTracker", "maximum_drawdown_from"]
