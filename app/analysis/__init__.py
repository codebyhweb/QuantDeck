"""Market analysis: indicators and the analytical views built on them.

Every module here is pure: it takes candle frames (or values derived from them)
and returns analysis. Nothing reads a clock, a database or MetaTrader 5, so the
whole layer is deterministic and directly testable.
"""

from __future__ import annotations

__all__: list[str] = []
