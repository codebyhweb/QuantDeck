"""MetaTrader 5 integration layer.

* :mod:`app.mt5.connection`  - terminal lifecycle, terminal/account metadata.
* :mod:`app.mt5.symbols`     - symbol discovery, validation and selection.
* :mod:`app.mt5.market_data` - real candles and real ticks.

This package intentionally re-exports nothing: the ``MetaTrader5`` package is
imported lazily by the modules that need it, so importing ``app.mt5`` (or any
other QuantDeck module) never fails on a machine where MT5 is unavailable.
"""

from __future__ import annotations
