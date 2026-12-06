#!/usr/bin/env python
"""Live MetaTrader 5 integration verification (Phase-1 requirement 27).

Performs **real** operations against a **real** terminal and prints PASS/FAIL for
each step. Nothing is mocked and nothing is fabricated: if a step cannot be
completed, it is reported as FAIL with the actual MT5 error.

Usage::

    python scripts/test_mt5_connection.py
    python scripts/test_mt5_connection.py --symbol EURUSD --candles 10

Exit codes: 0 all steps passed, 3 one or more MT5 steps failed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Config  # noqa: E402
from app.errors import ConfigError, MT5Error, QuantDeckError  # noqa: E402
from app.logging_config import configure_logging  # noqa: E402
from app.mt5.connection import (  # noqa: E402
    MT5_AVAILABLE,
    MT5Connection,
    unavailable_reason,
)
from app.mt5.market_data import MarketDataService  # noqa: E402
from app.mt5.symbols import SymbolService  # noqa: E402
from app.timeutils import format_utc  # noqa: E402

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"


class Report:
    """Collects step outcomes and prints them as they happen."""

    def __init__(self) -> None:
        self.steps: list[tuple[str, str, str]] = []

    def record(self, name: str, status: str, detail: str = "") -> None:
        self.steps.append((name, status, detail))
        suffix = f"  {detail}" if detail else ""
        print(f"[{status}] {name}{suffix}")

    @property
    def failed(self) -> int:
        return sum(1 for _, status, _ in self.steps if status == FAIL)

    def summary(self) -> str:
        lines = ["", "=" * 68, "Live MT5 integration summary", "=" * 68]
        for name, status, detail in self.steps:
            lines.append(f"  [{status}] {name}" + (f" - {detail}" if detail else ""))
        lines.append("=" * 68)
        lines.append(
            f"{len(self.steps) - self.failed}/{len(self.steps)} step(s) passed."
        )
        return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify real MT5 connectivity and data retrieval.")
    parser.add_argument("--env-file", default=None, help="Path to the dotenv file")
    parser.add_argument("--symbol", default=None, help="Symbol to fetch a tick and candles for")
    parser.add_argument("--candles", type=int, default=5, help="How many recent candles to fetch")
    parser.add_argument("--timeframe", default=None, help="Timeframe for the candle check")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        config = Config.load(args.env_file)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return ConfigError.exit_code

    configure_logging(config.log_level_name, config.log_path, secrets=config.secrets(), force=True)

    report = Report()
    print("QuantDeck - live MetaTrader 5 integration test")
    print(f"Database path : {config.database_path}")
    print(f"Configured symbols: {', '.join(config.symbols)}")
    print("-" * 68)

    # 1. Package availability ---------------------------------------------
    if not MT5_AVAILABLE:
        report.record("Import MetaTrader5 package", FAIL, unavailable_reason())
        print(report.summary())
        print("\nRESULT: FAIL - the MetaTrader5 package is not usable on this machine.")
        return MT5Error.exit_code
    report.record("Import MetaTrader5 package", PASS)

    connection = MT5Connection(config)
    try:
        # 2. Initialise ----------------------------------------------------
        try:
            connection.initialize()
        except QuantDeckError as exc:
            report.record("Initialize MT5 terminal", FAIL, str(exc))
            print(report.summary())
            print("\nRESULT: FAIL - MT5 could not be initialised.")
            return MT5Error.exit_code
        report.record("Initialize MT5 terminal", PASS, f"build {connection.version()}")

        # 3. Terminal information ------------------------------------------
        terminal = connection.terminal_info()
        if terminal is None:
            report.record("Read terminal information", FAIL, connection.error_text())
        else:
            report.record(
                "Read terminal information",
                PASS,
                f"{terminal.name} / {terminal.company} / connected={terminal.connected}",
            )
            print(f"        path          : {terminal.path}")
            print(f"        data path     : {terminal.data_path}")
            print(f"        max bars      : {terminal.maxbars}")
            print(f"        trade allowed : {terminal.trade_allowed}")

        # 4. Account information -------------------------------------------
        account = connection.account_info()
        if account is None:
            report.record("Read account information", FAIL, "not logged in?")
        else:
            report.record(
                "Read account information",
                PASS,
                f"{account.login} / {account.server} / {account.trade_mode_name}",
            )
            print(f"        currency      : {account.currency}   leverage: 1:{account.leverage}")
            print(f"        balance       : {account.balance}   equity: {account.equity}")

        symbols_service = SymbolService(connection)

        # 5. Discover symbols ----------------------------------------------
        try:
            names = symbols_service.available_names()
        except QuantDeckError as exc:
            report.record("Discover broker symbols", FAIL, str(exc))
            names = []
        else:
            report.record("Discover broker symbols", PASS if names else FAIL, f"{len(names)} symbol(s)")
            if names:
                print(f"        first five    : {', '.join(names[:5])}")

        # 6. Validate the configured symbols -------------------------------
        resolved: list[str] = []
        if names:
            resolutions = symbols_service.resolve_many(config.symbols)
            for resolution in resolutions:
                if resolution.ok and resolution.details is not None:
                    resolved.append(resolution.details.symbol)
                    report.record(
                        f"Validate symbol {resolution.requested}",
                        PASS,
                        f"broker symbol={resolution.details.symbol} "
                        f"digits={resolution.details.digits} point={resolution.details.point}",
                    )
                else:
                    detail = resolution.error or "not found"
                    if resolution.suggestions:
                        detail += f" | close matches: {', '.join(resolution.suggestions)}"
                    report.record(f"Validate symbol {resolution.requested}", FAIL, detail)
        else:
            report.record("Validate configured symbols", SKIP, "no broker symbol list available")

        market = MarketDataService(connection, config)
        target = args.symbol or (resolved[0] if resolved else None)
        timeframe = args.timeframe or config.default_timeframe

        # 7. Real tick -----------------------------------------------------
        if target is None:
            report.record("Retrieve one real tick", SKIP, "no valid symbol available")
        else:
            try:
                tick = market.fetch_tick(target)
            except QuantDeckError as exc:
                report.record("Retrieve one real tick", FAIL, str(exc))
            else:
                report.record(
                    "Retrieve one real tick",
                    PASS,
                    f"{target} bid={tick.bid} ask={tick.ask} spread={tick.spread}",
                )
                print(f"        tick time     : {format_utc(tick.timestamp, suffix=True)}")

        # 8. Real candles --------------------------------------------------
        if target is None:
            report.record("Retrieve real candles", SKIP, "no valid symbol available")
        else:
            try:
                frame = market.fetch_latest_candles(target, timeframe, max(1, args.candles))
            except QuantDeckError as exc:
                report.record("Retrieve real candles", FAIL, str(exc))
            else:
                if frame.empty:
                    report.record("Retrieve real candles", FAIL, "MT5 returned no candles")
                else:
                    first = frame.iloc[0]
                    last = frame.iloc[-1]
                    report.record(
                        "Retrieve real candles",
                        PASS,
                        f"{len(frame)} {target} {timeframe} candle(s)",
                    )
                    print(
                        f"        oldest        : {first['timestamp']} "
                        f"O={first['open']} H={first['high']} L={first['low']} C={first['close']}"
                    )
                    print(
                        f"        newest        : {last['timestamp']} "
                        f"O={last['open']} H={last['high']} L={last['low']} C={last['close']}"
                    )

        overall_failed = report.failed > 0
    finally:
        # 9. Clean shutdown -------------------------------------------------
        was_initialized = connection.initialized
        connection.shutdown()
        if was_initialized:
            report.record("Shutdown MT5 connection", PASS)
        else:
            report.record("Shutdown MT5 connection", SKIP, "never initialised")

    print(report.summary())
    if report.failed:
        print("\nRESULT: FAIL - see the failing steps above.")
        return MT5Error.exit_code

    print("\nRESULT: PASS - real MT5 data was retrieved and the connection closed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
