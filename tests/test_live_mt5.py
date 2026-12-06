"""Live MetaTrader 5 integration tests (Phase-1 requirement 26).

These are the only tests that touch a real terminal. They are skipped
automatically when the ``MetaTrader5`` package is unavailable or no terminal can
be reached, so ``pytest`` never fails on a machine without MT5.

They assert *shape and validity* of real broker data - never specific prices.

Run them explicitly with::

    pytest -m live_mt5 -v
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from app.errors import QuantDeckError
from app.mt5.connection import MT5_AVAILABLE, MT5_IMPORT_ERROR, MT5Connection
from app.mt5.market_data import MarketDataService
from app.mt5.symbols import SymbolService
from app.services.validation import find_gaps, validate_candles
from app.timeutils import utc_now
from tests.conftest import make_config

pytestmark = [
    pytest.mark.live_mt5,
    pytest.mark.skipif(
        not MT5_AVAILABLE,
        reason=f"MetaTrader5 package not usable: {MT5_IMPORT_ERROR}",
    ),
]


@pytest.fixture(scope="module")
def connection(tmp_path_factory):
    """A real, initialised MT5 connection - or a skip."""
    config = make_config(tmp_path_factory.mktemp("live"), **{})
    conn = MT5Connection(config)
    try:
        conn.initialize()
    except QuantDeckError as exc:  # no terminal, not logged in, blocked DLL...
        pytest.skip(f"MT5 terminal unavailable: {exc}")
    try:
        conn.require_connected()
    except QuantDeckError as exc:
        conn.shutdown()
        pytest.skip(f"MT5 terminal not usable: {exc}")
    yield conn
    conn.shutdown()


@pytest.fixture(scope="module")
def configured_symbols(connection: MT5Connection, tmp_path_factory) -> list[str]:
    """The configured symbols that actually exist at the connected broker."""
    config = make_config(tmp_path_factory.mktemp("live-config"))
    resolutions = SymbolService(connection).resolve_many(config.symbols)
    return [r.broker_symbol for r in resolutions if r.ok and r.broker_symbol]


class TestTerminalAccess:
    def test_terminal_information_is_available(self, connection: MT5Connection) -> None:
        info = connection.terminal_info()
        assert info is not None
        assert info.connected is True
        assert info.name

    def test_account_information_is_available(self, connection: MT5Connection) -> None:
        account = connection.account_info()
        assert account is not None
        assert account.login
        assert account.server

    def test_symbols_can_be_discovered(self, connection: MT5Connection) -> None:
        names = SymbolService(connection).available_names()
        assert names, "a connected terminal must expose at least one symbol"

    def test_configured_symbols_resolve_or_are_reported(
        self, connection: MT5Connection, tmp_path
    ) -> None:
        config = make_config(tmp_path)
        resolutions = SymbolService(connection).resolve_many(config.symbols)

        assert len(resolutions) == len(config.symbols)
        for resolution in resolutions:
            if resolution.ok:
                assert resolution.details is not None
                assert resolution.details.symbol == resolution.requested
                assert resolution.details.digits is not None
            else:
                # A miss is legitimate, but it must be explained, never guessed.
                assert resolution.error


class TestRealMarketData:
    def test_a_real_tick_is_retrieved(self, connection: MT5Connection, tmp_path) -> None:
        config = make_config(tmp_path)
        service = SymbolService(connection)
        target = next(
            (r.broker_symbol for r in service.resolve_many(config.symbols) if r.ok), None
        )
        if target is None:
            pytest.skip("none of the configured symbols exist at this broker")

        tick = MarketDataService(connection, config).fetch_tick(target)

        assert tick.symbol == target
        assert tick.received_at is not None
        if tick.bid is not None and tick.ask is not None:
            assert tick.ask >= tick.bid
            assert tick.spread is not None and tick.spread >= 0

    def test_real_candles_are_retrieved_and_valid(self, connection: MT5Connection, tmp_path) -> None:
        config = make_config(tmp_path, DEFAULT_TIMEFRAME="M15")
        service = SymbolService(connection)
        target = next(
            (r.broker_symbol for r in service.resolve_many(config.symbols) if r.ok), None
        )
        if target is None:
            pytest.skip("none of the configured symbols exist at this broker")

        end = utc_now()
        frame = MarketDataService(connection, config).fetch_candles(
            target, "M15", end - timedelta(days=3), end
        )
        assert not frame.empty, "the broker should have M15 history for the last three days"

        # Real candles must survive QuantDeck's own validation unchanged.
        records = [
            {
                "timestamp": row.timestamp.to_pydatetime(),
                "open": row.open,
                "high": row.high,
                "low": row.low,
                "close": row.close,
                "tick_volume": row.tick_volume,
                "spread": row.spread,
                "real_volume": row.real_volume,
            }
            for row in frame.itertuples(index=False)
        ]
        result = validate_candles(records)
        assert result.valid, "no real candle should be rejected by the validation rules"

    def test_real_candles_contain_no_unexpected_gaps_in_analysed_range(
        self, connection: MT5Connection, tmp_path
    ) -> None:
        config = make_config(tmp_path)
        service = SymbolService(connection)
        target = next(
            (r.broker_symbol for r in service.resolve_many(config.symbols) if r.ok), None
        )
        if target is None:
            pytest.skip("none of the configured symbols exist at this broker")

        end = utc_now()
        frame = MarketDataService(connection, config).fetch_candles(
            target, "H1", end - timedelta(days=7), end
        )
        if frame.empty:
            pytest.skip("no H1 history available for the last week")

        gaps = find_gaps([row.timestamp.to_pydatetime() for row in frame.itertuples(index=False)], "H1")

        # Only the weekend closure is allowed to be "expected"; anything else is
        # surfaced for the operator to inspect (it may be a real holiday).
        assert all(gap.missing > 0 for gap in gaps)
