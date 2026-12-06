"""Signal engine: scoring, risk, the strategy and its persisted journal.

The layering is deliberate and one-directional:

``app.analysis``  -> raw indicators and analytical views (pure)
``app.signals``   -> settings, models, scoring, risk, strategy, explanation
``app.services``  -> orchestration and persistence

Nothing in ``app.signals`` touches SQLite or MetaTrader 5, so a strategy can be
evaluated in a test from a hand-built context with no infrastructure at all.
"""

from __future__ import annotations

__all__: list[str] = []
