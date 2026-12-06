"""Phase 3: historical backtesting, trade-outcome simulation and analytics.

The package is split the same way Phase 2 is, for the same reason:

* this package imports nothing from SQLite or MetaTrader5, so every outcome rule
  can be tested by hand with literal bars and numbers;
* the replay reuses :class:`app.signals.strategy.TrendPullbackV1` unchanged, so
  the backtest measures the strategy that exists rather than a copy of it.

Nothing here places an order. There is no order placement, no position management
and no connection to a trading account - only historical candles in, statistics
out.
"""

from __future__ import annotations

__all__ = [
    "account",
    "data",
    "execution",
    "metrics",
    "models",
    "pnl",
    "replay",
    "report",
    "settings",
]
