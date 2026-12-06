"""Service layer: business rules that sit between MT5 and SQLite.

Import the specific modules (``app.services.validation``,
``app.services.history_service``, ``app.services.health_service``) - this package
keeps no re-export facade so it stays obvious where each name comes from.
"""

from __future__ import annotations
