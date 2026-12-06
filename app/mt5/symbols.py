"""Symbol discovery, validation and selection.

Phase-1 requirements 12-14. Three rules drive the design:

1. Everything shown comes from the connected broker - nothing is invented.
2. A requested symbol is *never* silently substituted. If ``EURUSD`` is missing
   because the broker calls it ``EURUSDm``, QuantDeck reports the miss and lists
   close matches, and the operator decides.
3. A symbol that exists but is hidden is made visible with
   ``mt5.symbol_select(symbol, True)``, and the return value is checked.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from app.errors import MT5DataError, MT5SymbolError, QuantDeckError
from app.logging_config import get_logger
from app.mt5.connection import MT5Connection

logger = get_logger(__name__)

#: Longest leading run of ASCII letters in a symbol name.
_LEADING_ALPHA = re.compile(r"^[A-Za-z]+")


def derive_currencies(symbol: str) -> tuple[str | None, str | None]:
    """Best-effort ``(base, quote)`` currency split for a symbol name.

    Forex names are six letters (``EURUSD``, ``XAUUSD``). Brokers decorate them
    with a suffix, so only the *leading* alphabetic run is considered; anything
    that is not at least six letters (``GOLD``, ``US500``, ``UK100``) yields
    ``(None, None)`` rather than a guess.

    This is a label for reporting only. It never changes which MT5 symbol is
    requested, and it is never used to validate anything.
    """
    match = _LEADING_ALPHA.match(symbol or "")
    if not match:
        return None, None
    letters = match.group(0).upper()
    if len(letters) < 6:
        return None, None
    return letters[:3], letters[3:6]


@dataclass(frozen=True, slots=True)
class SymbolDetails:
    """Everything QuantDeck needs to know about one broker symbol.

    Field names mirror the ``market_symbols`` table exactly. Values come
    straight from ``mt5.symbol_info()`` except ``base_currency``/``quote_currency``,
    which are derived by :func:`derive_currencies`.
    """

    symbol: str
    description: str | None = None
    base_currency: str | None = None
    quote_currency: str | None = None
    currency_base: str | None = None
    currency_profit: str | None = None
    digits: int | None = None
    point: float | None = None
    trade_tick_size: float | None = None
    trade_tick_value: float | None = None
    volume_min: float | None = None
    volume_max: float | None = None
    volume_step: float | None = None
    is_visible: bool = False
    is_selected: bool = False
    path: str | None = None

    @classmethod
    def from_namedtuple(cls, info: Any) -> "SymbolDetails":
        base, quote = derive_currencies(getattr(info, "name", "") or "")

        def get(name: str, default: Any = None) -> Any:
            value = getattr(info, name, default)
            return default if value is None else value

        point = get("point")
        return cls(
            symbol=str(get("name", "")),
            description=get("description"),
            base_currency=base,
            quote_currency=quote,
            currency_base=get("currency_base"),
            currency_profit=get("currency_profit"),
            digits=get("digits"),
            point=float(point) if point is not None else None,
            trade_tick_size=get("trade_tick_size"),
            trade_tick_value=get("trade_tick_value"),
            volume_min=get("volume_min"),
            volume_max=get("volume_max"),
            volume_step=get("volume_step"),
            is_visible=bool(get("visible", False)),
            is_selected=bool(get("select", False)),
            path=get("path"),
        )


@dataclass(frozen=True, slots=True)
class SymbolResolution:
    """Outcome of validating one requested symbol against the live broker."""

    requested: str
    details: SymbolDetails | None = None
    suggestions: tuple[str, ...] = ()
    error: str | None = None
    selection_performed: bool = False

    @property
    def ok(self) -> bool:
        return self.details is not None

    @property
    def broker_symbol(self) -> str | None:
        """The exact broker symbol name that will be used for data requests."""
        return self.details.symbol if self.details else None


class SymbolService:
    """Reads the broker symbol list and validates configured symbols."""

    def __init__(self, connection: MT5Connection) -> None:
        self.connection = connection
        #: Cached broker symbol listing, used only for close-match suggestions.
        self._symbol_pool: tuple[str, ...] | None = None

    # -- discovery ---------------------------------------------------------
    def available_names(self) -> list[str]:
        """Every symbol name the broker exposes (real data from MT5)."""
        self.connection.require_connected()
        import MetaTrader5 as mt5  # local import: keeps this module importable off-Windows

        symbols = mt5.symbols_get()
        if symbols is None:
            raise MT5DataError(
                f"mt5.symbols_get() returned None (MT5 error {self.connection.error_text()})."
            )
        names = sorted({str(getattr(s, "name", "")) for s in symbols if getattr(s, "name", None)})
        logger.debug("Broker exposes %d symbols.", len(names))
        return names

    def discover(self, group: str | None = None) -> list[SymbolDetails]:
        """Full symbol metadata, optionally filtered by an MT5 group mask."""
        self.connection.require_connected()
        import MetaTrader5 as mt5

        raw = mt5.symbols_get(group) if group else mt5.symbols_get()
        if raw is None:
            raise MT5DataError(
                f"mt5.symbols_get({group!r}) returned None (MT5 error {self.connection.error_text()})."
            )
        details = [SymbolDetails.from_namedtuple(item) for item in raw]
        logger.info("Discovered %d broker symbols.", len(details))
        return details

    def get(self, symbol: str) -> SymbolDetails | None:
        """``mt5.symbol_info(symbol)`` as a :class:`SymbolDetails`, or ``None``."""
        self.connection.require_package()
        import MetaTrader5 as mt5

        info = mt5.symbol_info(symbol)
        if info is None:
            # Not an error yet: the caller decides whether a miss is fatal.
            logger.debug("mt5.symbol_info(%r) returned None (error %s).", symbol, self.connection.error_text())
            return None
        return SymbolDetails.from_namedtuple(info)

    # -- suggestions -------------------------------------------------------
    def _symbol_pool_names(self) -> tuple[str, ...]:
        """All broker symbol names, enumerated at most once per service instance.

        ``mt5.symbols_get()`` is expensive on brokers that expose thousands of
        symbols, and without caching every miss would re-enumerate the entire
        list. A failed enumeration is cached as empty: suggestions are advisory
        and must never turn a "symbol not found" report into a connection error.
        """
        if self._symbol_pool is None:
            try:
                self._symbol_pool = tuple(self.available_names())
            except (QuantDeckError, ImportError) as exc:
                # ImportError covers a broken/blocked native extension that
                # reported as available at import time. Suggestions are advisory:
                # they must never turn a "symbol not found" report into a crash.
                logger.debug("Broker symbol listing unavailable for suggestions: %s", exc)
                self._symbol_pool = ()
        return self._symbol_pool

    def suggestions(
        self, symbol: str, *, limit: int = 5, pool: Sequence[str] | None = None
    ) -> tuple[str, ...]:
        """Close broker symbol names for a misspelled/unknown *symbol*.

        Suggestions are advisory text only - they are never auto-selected - and
        this method never raises. If the broker symbol list cannot be read, an
        empty tuple is returned and the caller still reports the symbol error.
        """
        names = list(pool) if pool is not None else list(self._symbol_pool_names())
        if not names:
            return ()

        target = (symbol or "").upper()
        if not target:
            return ()
        matches: list[str] = []

        # 1. Case-insensitive exact match (broker uses e.g. "eurusd").
        for name in names:
            if name.upper() == target:
                matches.append(name)

        # 2. Same base symbol with a broker suffix/prefix ("EURUSDm", "EURUSD.a").
        for name in names:
            upper = name.upper()
            if upper == target or name in matches:
                continue
            if upper.startswith(target) or upper.endswith(target) or target in upper:
                matches.append(name)

        # 3. Fuzzy fallback.
        for name in difflib.get_close_matches(target, names, n=limit, cutoff=0.6):
            if name not in matches:
                matches.append(name)

        return tuple(matches[:limit])

    # -- validation --------------------------------------------------------
    def resolve(self, symbol: str, *, select: bool = True) -> SymbolResolution:
        """Validate one requested symbol against the live broker.

        Never substitutes another symbol. When the symbol exists but is hidden,
        it is selected via ``mt5.symbol_select`` and the result is checked.
        """
        requested = (symbol or "").strip().upper()
        if not requested:
            return SymbolResolution(requested=symbol, error="Empty symbol name.")

        details = self.get(requested)
        if details is None:
            code, message = self.connection.last_error()
            return SymbolResolution(
                requested=requested,
                suggestions=self.suggestions(requested),
                error=(
                    f"Symbol {requested!r} does not exist at this broker "
                    f"(mt5.symbol_info error {code}: {message})."
                ),
            )

        selection_performed = False
        if select and not (details.is_visible and details.is_selected):
            details, selection_performed = self._select(requested, details)

        return SymbolResolution(
            requested=requested,
            details=details,
            selection_performed=selection_performed,
        )

    def resolve_many(self, symbols: Iterable[str], *, select: bool = True) -> list[SymbolResolution]:
        """Resolve several symbols.

        The broker symbol listing is fetched lazily and at most once - only if a
        miss actually needs close matches - so resolving a list of unknown
        symbols does not re-enumerate the broker's symbols for each one.
        """
        return [self.resolve(symbol, select=select) for symbol in symbols]

    def ensure_selected(self, symbol: str) -> SymbolDetails:
        """Return symbol metadata, making the symbol visible if necessary.

        Raises:
            MT5SymbolError: the symbol does not exist, or selection failed.
        """
        details = self.get(symbol)
        if details is None:
            raise MT5SymbolError(
                f"Symbol {symbol!r} does not exist at this broker "
                f"(mt5.symbol_info error {self.connection.error_text()})."
            )
        if details.is_visible and details.is_selected:
            return details
        selected, _ = self._select(symbol, details)
        return selected

    # -- internals ---------------------------------------------------------
    def _select(self, symbol: str, details: SymbolDetails) -> tuple[SymbolDetails, bool]:
        """Run ``mt5.symbol_select(symbol, True)`` and check the result."""
        import MetaTrader5 as mt5

        ok = mt5.symbol_select(symbol, True)
        if not ok:
            raise MT5SymbolError(
                f"mt5.symbol_select({symbol!r}, True) failed "
                f"(MT5 error {self.connection.error_text()}). The broker may have "
                "removed the symbol or it may be unavailable for this account."
            )
        refreshed = self.get(symbol) or details
        logger.info(
            "Selected hidden symbol %s in the Market Watch window (visible=%s, selected=%s).",
            symbol,
            refreshed.is_visible,
            refreshed.is_selected,
        )
        return refreshed, True


def format_symbol_table(rows: Sequence[SymbolDetails]) -> str:
    """Render symbols as a fixed-width table for the CLI."""
    header = f"{'SYMBOL':<14} {'DESCRIPTION':<34} {'DIGITS':>6} {'POINT':>12}"
    lines = [header, "-" * len(header)]
    for row in rows:
        description = (row.description or "-")[:34]
        digits = "-" if row.digits is None else str(row.digits)
        point = "-" if row.point is None else f"{row.point:g}"
        lines.append(f"{row.symbol:<14} {description:<34} {digits:>6} {point:>12}")
    return "\n".join(lines)


__all__ = [
    "SymbolDetails",
    "SymbolResolution",
    "SymbolService",
    "derive_currencies",
    "format_symbol_table",
]
