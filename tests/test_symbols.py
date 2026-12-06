"""Symbol validation, suggestion and selection tests.

These cover the QA-found defect where ``SymbolService.suggestions()`` - documented
as advisory and never-raising - could propagate a connection error from the broker
symbol listing, masking the real "symbol not found" report.
"""

from __future__ import annotations

from typing import Sequence

import pytest

from app.errors import MT5ConnectionError, MT5SymbolError
from app.mt5.symbols import (
    SymbolDetails,
    SymbolService,
    derive_currencies,
    format_symbol_table,
)

#: A broker where the configured names are spelled with suffixes.
BROKER_SYMBOLS = (
    "AUDUSD",
    "EURUSD",
    "EURUSDm",
    "GBPUSD",
    "USDJPY",
    "XAUUSD",
    "XAUUSDm",
)


class StubConnection:
    """Duck-typed stand-in for :class:`MT5Connection`."""

    def __init__(self, *, connected: bool = True, error: tuple[int, str] = (-1, "no symbol")) -> None:
        self.connected = connected
        self.error = error

    def require_package(self) -> None:
        return None

    def require_connected(self) -> None:
        if not self.connected:
            raise MT5ConnectionError("The MT5 terminal is running but not connected to the broker.")

    def last_error(self) -> tuple[int, str]:
        return self.error

    def error_text(self) -> str:
        return f"{self.error[0]}: {self.error[1]}"


class StubSymbolService(SymbolService):
    """SymbolService with the MT5 calls replaced by in-memory behaviour."""

    def __init__(
        self,
        *,
        known: dict[str, SymbolDetails] | None = None,
        names: Sequence[str] | None = BROKER_SYMBOLS,
        names_error: Exception | None = None,
        connection: StubConnection | None = None,
    ) -> None:
        super().__init__(connection or StubConnection())  # type: ignore[arg-type]
        self._known = dict(known or {})
        self._names = tuple(names) if names is not None else ()
        self._names_error = names_error
        self.name_calls = 0

    def get(self, symbol: str) -> SymbolDetails | None:  # type: ignore[override]
        return self._known.get(symbol)

    def available_names(self) -> list[str]:  # type: ignore[override]
        self.name_calls += 1
        # Mirror the real implementation, which requires a connected terminal
        # before enumerating the broker's symbols.
        self.connection.require_connected()
        if self._names_error is not None:
            raise self._names_error
        return list(self._names)


def details(symbol: str, *, visible: bool = True, selected: bool = True) -> SymbolDetails:
    return SymbolDetails(
        symbol=symbol, description=f"{symbol} desc", digits=5, point=0.00001,
        is_visible=visible, is_selected=selected,
    )


# ---------------------------------------------------------------------------
# Currency derivation
# ---------------------------------------------------------------------------
class TestDeriveCurrencies:
    @pytest.mark.parametrize(
        ("symbol", "expected"),
        [
            ("EURUSD", ("EUR", "USD")),
            ("XAUUSD", ("XAU", "USD")),
            ("EURUSDm", ("EUR", "USD")),      # MetaQuotes-style suffix
            ("EURUSD.a", ("EUR", "USD")),     # dotted suffix
            ("USDJPY_ecn", ("USD", "JPY")),   # underscore suffix
            ("eurusd", ("EUR", "USD")),       # lower case
            ("GOLD", (None, None)),           # too short to split - never guessed
            ("US500", (None, None)),          # index, not a currency pair
            ("", (None, None)),
        ],
    )
    def test_derivation(self, symbol: str, expected: tuple[str | None, str | None]) -> None:
        assert derive_currencies(symbol) == expected


# ---------------------------------------------------------------------------
# Suggestions - must be advisory and must never raise
# ---------------------------------------------------------------------------
class TestSuggestions:
    def test_exact_case_insensitive_match(self) -> None:
        service = StubSymbolService(names=("eurusd", "GBPUSD"))

        assert "eurusd" in service.suggestions("EURUSD")

    def test_broker_suffix_variants_are_suggested(self) -> None:
        service = StubSymbolService()

        suggestions = service.suggestions("XAUUSD")

        assert "XAUUSDm" in suggestions
        # The exact symbol is preferred over the variant.
        assert suggestions[0] == "XAUUSD"

    def test_fuzzy_match_for_a_typo(self) -> None:
        service = StubSymbolService()

        assert "EURUSD" in service.suggestions("EURUDS")

    def test_limit_is_respected(self) -> None:
        service = StubSymbolService()

        assert len(service.suggestions("USD", limit=2)) <= 2

    def test_empty_target_yields_nothing(self) -> None:
        service = StubSymbolService()

        assert service.suggestions("") == ()

    def test_unconnected_terminal_returns_empty_instead_of_raising(self) -> None:
        service = StubSymbolService(connection=StubConnection(connected=False))

        assert service.suggestions("EURUSD") == ()

    @pytest.mark.parametrize(
        "error",
        [
            MT5ConnectionError("terminal not connected"),
            ImportError("DLL load failed while importing _core"),
        ],
    )
    def test_listing_failures_never_escape(self, error: Exception) -> None:
        service = StubSymbolService(names_error=error)

        assert service.suggestions("EURUSD") == ()

    def test_listing_failure_is_cached_and_not_retried(self) -> None:
        service = StubSymbolService(names_error=MT5ConnectionError("down"))

        service.suggestions("EURUSD")
        service.suggestions("GBPUSD")

        assert service.name_calls == 1, "a failed listing must not be retried per symbol"

    def test_successful_listing_is_fetched_once(self) -> None:
        service = StubSymbolService()

        for symbol in ("EURUSD", "GBPUSD", "USDJPY"):
            service.suggestions(symbol)

        assert service.name_calls == 1


# ---------------------------------------------------------------------------
# Resolution - never substitutes a symbol
# ---------------------------------------------------------------------------
class TestResolve:
    def test_present_symbol_resolves_to_the_broker_name(self) -> None:
        service = StubSymbolService(known={"EURUSD": details("EURUSD")})

        resolution = service.resolve("EURUSD")

        assert resolution.ok
        assert resolution.broker_symbol == "EURUSD"
        assert resolution.selection_performed is False

    def test_missing_symbol_reports_error_and_suggestions_without_raising(self) -> None:
        service = StubSymbolService()  # broker has no "USDCAD"

        resolution = service.resolve("USDCAD")

        assert not resolution.ok
        assert resolution.details is None
        assert resolution.broker_symbol is None
        assert "does not exist at this broker" in (resolution.error or "")

    def test_missing_symbol_still_reports_when_the_listing_is_unavailable(self) -> None:
        service = StubSymbolService(names_error=MT5ConnectionError("terminal not connected"))

        resolution = service.resolve("EURUSD")

        assert not resolution.ok
        assert resolution.suggestions == ()
        assert "does not exist at this broker" in (resolution.error or "")

    def test_no_silent_substitution_when_only_a_variant_exists(self) -> None:
        # The broker spells it "EURUSDm"; requesting "EURUSD" must NOT resolve.
        service = StubSymbolService(known={"EURUSDm": details("EURUSDm")})

        resolution = service.resolve("EURUSD")

        assert not resolution.ok
        assert resolution.broker_symbol is None
        assert "EURUSDm" in resolution.suggestions

    def test_hidden_symbol_is_reported_as_not_selected(self) -> None:
        service = StubSymbolService(known={"EURUSD": details("EURUSD")})

        resolution = service.resolve("EURUSD", select=False)

        assert resolution.ok
        assert resolution.selection_performed is False

    def test_empty_symbol_name_is_rejected(self) -> None:
        resolution = StubSymbolService().resolve("   ")

        assert not resolution.ok
        assert resolution.error == "Empty symbol name."

    def test_lower_case_input_is_normalised(self) -> None:
        service = StubSymbolService(known={"EURUSD": details("EURUSD")})

        resolution = service.resolve("eurusd")

        assert resolution.ok and resolution.requested == "EURUSD"


# ---------------------------------------------------------------------------
# Batch resolution
# ---------------------------------------------------------------------------
class TestResolveMany:
    def test_every_requested_symbol_gets_a_result(self) -> None:
        service = StubSymbolService(known={"EURUSD": details("EURUSD")})

        resolutions = service.resolve_many(["EURUSD", "NOPE", "GBPUSD"])

        assert [r.requested for r in resolutions] == ["EURUSD", "NOPE", "GBPUSD"]
        assert [r.ok for r in resolutions] == [True, False, False]

    def test_broker_listing_is_enumerated_at_most_once(self) -> None:
        service = StubSymbolService()  # every symbol misses

        service.resolve_many(["AAA", "BBB", "CCC", "DDD"])

        assert service.name_calls == 1, "a miss must not re-enumerate the broker symbol list"

    def test_batch_survives_an_unavailable_listing(self) -> None:
        service = StubSymbolService(names_error=MT5ConnectionError("down"))

        resolutions = service.resolve_many(["AAA", "BBB"])

        assert len(resolutions) == 2
        assert all(not r.ok for r in resolutions)


# ---------------------------------------------------------------------------
# Selection guard and rendering
# ---------------------------------------------------------------------------
class TestEnsureSelected:
    def test_unknown_symbol_raises(self) -> None:
        service = StubSymbolService()

        with pytest.raises(MT5SymbolError) as excinfo:
            service.ensure_selected("NOPE")

        assert "does not exist at this broker" in str(excinfo.value)

    def test_already_visible_symbol_is_returned_unchanged(self) -> None:
        service = StubSymbolService(known={"EURUSD": details("EURUSD")})

        assert service.ensure_selected("EURUSD").symbol == "EURUSD"


class TestFormatSymbolTable:
    def test_table_contains_header_and_rows(self) -> None:
        table = format_symbol_table([details("EURUSD"), details("XAUUSD")])

        lines = table.splitlines()
        assert "SYMBOL" in lines[0]
        assert "DIGITS" in lines[0]
        assert "EURUSD" in table and "XAUUSD" in table

    def test_empty_table_still_renders_a_header(self) -> None:
        assert "SYMBOL" in format_symbol_table([])
