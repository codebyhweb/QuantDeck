"""QuantDeck - local MetaTrader 5 market-data infrastructure, signal engine, historical backtester, and adaptive learning.

Phase 1: connect to a real MT5 terminal, download real broker market data,
validate it, and store it reliably in a local SQLite database.

Phase 2: a deterministic, explainable analysis engine on top of that data -
indicators, trend, momentum, volatility, market structure, support/resistance,
multi-timeframe context, a rule-based strategy and a persisted signal journal.

Phase 3: chronological historical replay, trade outcome simulation,
performance metrics, and backtest analytics.

Phase 4: adaptive learning, signal performance memory, empirical probability
calibration, market-regime classification, drift monitoring and chronological validation.

Phase 5: production readiness, live signal monitoring, decision support, preflight
verification, risk calculation, and final system integration.

Still out of scope and deliberately absent: automatic order placement, live broker order
endpoints, and web/app surface. QuantDeck strictly produces signals for manual evaluation.
"""

from __future__ import annotations

__version__ = "5.0.0"
__phase__ = 5

__all__ = ["__version__", "__phase__"]
