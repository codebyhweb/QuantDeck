"""QuantDeck exception hierarchy.

Every error raised by QuantDeck derives from :class:`QuantDeckError`, which lets
the CLI print a single readable line for expected failures while the log file
still keeps the full traceback for debugging (see Phase-1 requirement 24).

``exit_code`` is the process exit code the CLI uses for that error class.
"""

from __future__ import annotations


class QuantDeckError(Exception):
    """Base class for every error QuantDeck raises deliberately."""

    exit_code = 1


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
class ConfigError(QuantDeckError):
    """Configuration is missing or malformed (bad .env, invalid timeframe...)."""

    exit_code = 2


# --------------------------------------------------------------------------
# MetaTrader 5
# --------------------------------------------------------------------------
class MT5Error(QuantDeckError):
    """Base class for every MetaTrader 5 problem."""

    exit_code = 3


class MT5UnavailableError(MT5Error):
    """The ``MetaTrader5`` Python package could not be imported.

    Typically means QuantDeck is running outside Windows, or the package was
    never installed in the active virtual environment.
    """


class MT5ConnectionError(MT5Error):
    """``mt5.initialize()`` failed, or the terminal is not connected/logged in."""


class MT5SymbolError(MT5Error):
    """A requested symbol does not exist at the broker."""


class MT5DataError(MT5Error):
    """An MT5 market-data request failed (rates or tick)."""


# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------
class DatabaseError(QuantDeckError):
    """SQLite schema, write or read failure."""

    exit_code = 4
