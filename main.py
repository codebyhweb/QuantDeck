#!/usr/bin/env python
"""QuantDeck command line interface - Phase 1.

Real MT5 market data, stored locally in SQLite. No signals, no predictions and
no order execution exist anywhere in this program.

Commands::

    python main.py health
    python main.py symbols
    python main.py tick EURUSD
    python main.py sync-history
    python main.py sync-history --full
    python main.py candles EURUSD M15 --limit 20
    python main.py gaps EURUSD M15
    python main.py db-status
    python main.py init-db

Exit codes: 0 success, 1 generic error, 2 configuration, 3 MT5, 4 database.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

# Allow `python main.py` from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Third-party packages the app modules import unconditionally. Checked before any
# app.* import so that running under the wrong interpreter produces a readable
# message instead of a traceback - an easy mistake to make on a machine with
# several Pythons installed, where only one of them has QuantDeck's dependencies.
# MetaTrader5 is deliberately absent: app.mt5.connection guards that import, so
# commands that do not touch the terminal still work without it.
REQUIRED_PACKAGES = ("dotenv", "pandas")


def _missing_packages() -> list[str]:
    """Required packages that this interpreter cannot import."""
    import importlib.util

    return [name for name in REQUIRED_PACKAGES if importlib.util.find_spec(name) is None]


_missing = _missing_packages()
if _missing:
    print(
        f"QuantDeck cannot start: missing packages: {', '.join(_missing)}.",
        file=sys.stderr,
    )
    print(
        f"Interpreter : Python {sys.version.split()[0]}",
        file=sys.stderr,
    )
    print(f"Path        : {sys.executable}", file=sys.stderr)
    print(
        "QuantDeck's dependencies live in the project virtual environment. Run:\n"
        "    .\\.venv\\Scripts\\python.exe main.py health\n"
        "See README section 5 if that environment does not exist yet; "
        "scripts\\create_venv.ps1 builds it on the right Python version.",
        file=sys.stderr,
    )
    raise SystemExit(2)

from app import __phase__, __version__  # noqa: E402
from app.config import Config, parse_symbols, parse_timeframes  # noqa: E402
from app.database.connection import Database  # noqa: E402
from app.database.repositories import STATUS_FAILED, STATUS_PARTIAL, Repositories  # noqa: E402
from app.database.schema import SCHEMA_VERSION, create_schema, get_schema_version  # noqa: E402
from app.errors import (  # noqa: E402
    ConfigError,
    DatabaseError,
    MT5Error,
    QuantDeckError,
)
from app.logging_config import configure_logging, get_logger  # noqa: E402
from app.mt5.connection import MT5Connection  # noqa: E402
from app.mt5.market_data import MarketDataService  # noqa: E402
from app.mt5.symbols import SymbolService, format_symbol_table  # noqa: E402
from app.services.health_service import HealthReport, HealthService  # noqa: E402
from app.services.history_service import HistoryService, SyncResult  # noqa: E402
from app.services.validation import (  # noqa: E402
    find_gaps,
    summarize_gaps,
    unexpected_missing_bars,
)
from app.timeframes import TIMEFRAMES, normalize_timeframe  # noqa: E402
from app.timeutils import format_duration, format_utc, utc_now  # noqa: E402
from app.analysis.candles import (  # noqa: E402
    candle_close_time,
    closed_candles,
    describe_frame,
    frame_from_candle_rows,
)
from app.analysis.context import TimeframeAnalysis, analyze_timeframe  # noqa: E402
from app.services.signal_service import (  # noqa: E402
    SignalOutcome,
    SignalService,
)
from app.signals.models import (  # noqa: E402
    SIGNAL_BUY,
    SIGNAL_SELL,
    SIGNAL_WAIT,
)
from app.signals.settings import StrategySettings  # noqa: E402
from app.backtest.settings import (  # noqa: E402
    DEFAULT_COMMISSION_PER_LOT,
    DEFAULT_INITIAL_BALANCE,
    DEFAULT_LOT_SIZE,
    DEFAULT_SLIPPAGE_POINTS,
    DEFAULT_SPREAD_MODEL,
    DEFAULT_SWAP_PER_LOT_PER_NIGHT,
    BacktestSettings,
)
from app.backtest.report import (  # noqa: E402
    render_report_file,
    render_summary,
    render_trades,
)
from app.backtest.models import BacktestRunResult  # noqa: E402
from app.services.backtest_service import (  # noqa: E402
    BacktestService,
    build_breakdowns,
)
from app.services.learning_service import LearningService  # noqa: E402
from app.learning.models import MarketRegime, ModelStatus  # noqa: E402
from app.backtest.pnl import InstrumentSpec, spec_from_symbol_row  # noqa: E402
from app.monitoring.lock import ProcessLock  # noqa: E402
from app.services.monitoring_service import MonitoringService  # noqa: E402
from app.services.preflight_service import PreflightReport, PreflightService  # noqa: E402
from app.services.risk_calculator import RiskAssessment, compute_risk_assessment  # noqa: E402

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = ConfigError.exit_code
EXIT_MT5 = MT5Error.exit_code
EXIT_DATABASE = DatabaseError.exit_code

logger = get_logger("quantdeck.cli")

#: Default retention for `tick --store`, so repeated runs cannot grow the table
#: without bound (Phase-1 requirement 8).
DEFAULT_TICK_KEEP = 100


# ===========================================================================
# Argument parsing
# ===========================================================================
def _add_global_options(parser: argparse.ArgumentParser, *, suppress_defaults: bool = False) -> None:
    """Add the options that are valid both before and after a subcommand.

    ``suppress_defaults`` keeps the subcommand copies from overwriting a value
    that was already parsed by the top-level parser (the classic argparse
    parent-parser trap).
    """
    default: Any = argparse.SUPPRESS if suppress_defaults else None
    parser.add_argument(
        "--env-file",
        metavar="PATH",
        default=default,
        help="Path to the dotenv file (default: ./.env)",
    )
    parser.add_argument(
        "--log-level",
        metavar="LEVEL",
        default=default,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Override LOG_LEVEL from .env",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=argparse.SUPPRESS if suppress_defaults else False,
        help="Log warnings and errors only (console); the log file still gets everything.",
    )


def _command(
    subparsers: Any,
    name: str,
    help_text: str,
    handler: Any,
) -> argparse.ArgumentParser:
    """Create a subcommand that also accepts the global options."""
    sub = subparsers.add_parser(name, help=help_text)
    _add_global_options(sub, suppress_defaults=True)
    sub.set_defaults(handler=handler)
    return sub


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description=(
            f"{Config().app_name} Phase {__phase__} - real MetaTrader 5 market data with "
            "reliable local storage, a deterministic signal engine and a signal journal."
        ),
        epilog=(
            "All market data is read from a real MT5 terminal. QuantDeck never generates, "
            "simulates or interpolates prices, and it never places, modifies or closes an "
            "order. Signals are analysis only; a score is not a probability of profit."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"QuantDeck {__version__} (Phase {__phase__})")
    _add_global_options(parser)

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    _command(subparsers, "health", "Check the MT5 connection and the local database", command_health)

    symbols = _command(
        subparsers, "symbols", "Show broker symbols and validate the configured ones", command_symbols
    )
    symbols.add_argument("--all", action="store_true", help="List every symbol the broker offers")
    symbols.add_argument("--group", metavar="MASK", default=None, help="MT5 group mask, e.g. '*USD*'")
    symbols.add_argument("--search", metavar="TEXT", default=None, help="Substring filter (case-insensitive)")
    symbols.add_argument("--limit", type=int, default=50, help="Max rows to print (default: 50)")

    tick = _command(subparsers, "tick", "Fetch the broker's current tick for a symbol", command_tick)
    tick.add_argument("symbol", help="Exact broker symbol, e.g. EURUSD")
    tick.add_argument("--store", action="store_true", help="Persist the snapshot in market_ticks")
    tick.add_argument(
        "--keep",
        type=int,
        default=DEFAULT_TICK_KEEP,
        help=f"Snapshots kept per symbol when --store is used (default: {DEFAULT_TICK_KEEP})",
    )

    sync = _command(
        subparsers,
        "sync-history",
        "Download and store historical candles for the configured symbols",
        command_sync_history,
    )
    sync.add_argument("--full", action="store_true", help="Ignore stored data and re-request the full window")
    sync.add_argument("--symbols", metavar="LIST", default=None, help="Override SYMBOLS, e.g. EURUSD,XAUUSD")
    sync.add_argument(
        "--timeframes", metavar="LIST", default=None, help="Override SYNC_TIMEFRAMES, e.g. M15,H1"
    )

    candles = _command(subparsers, "candles", "Show the most recent stored candles", command_candles)
    candles.add_argument("symbol", help="Broker symbol, e.g. EURUSD")
    candles.add_argument("timeframe", help=f"One of: {', '.join(TIMEFRAMES)}")
    candles.add_argument("--limit", type=int, default=20, help="How many candles to show (default: 20)")

    gaps = _command(
        subparsers,
        "gaps",
        "Detect missing candles and separate market closures from real holes",
        command_gaps,
    )
    gaps.add_argument("symbol", help="Broker symbol, e.g. EURUSD")
    gaps.add_argument("timeframe", help=f"One of: {', '.join(TIMEFRAMES)}")
    gaps.add_argument("--limit", type=int, default=None, help="Only analyse the newest N stored candles")
    gaps.add_argument("--all", action="store_true", help="Also list gaps that are normal market closures")

    _command(subparsers, "db-status", "Summarise what is stored locally", command_db_status)
    _command(subparsers, "init-db", "Create the SQLite schema and exit", command_init_db)

    # -- Phase 2: signal engine -------------------------------------------
    indicators = _command(
        subparsers,
        "indicators",
        "Calculate indicators and analyse one symbol/timeframe (closed candles only)",
        command_indicators,
    )
    indicators.add_argument("symbol", help="Broker symbol, e.g. EURUSD")
    indicators.add_argument("timeframe", help=f"One of: {', '.join(TIMEFRAMES)}")

    signal = _command(
        subparsers,
        "signal",
        "Generate and explain a signal for one symbol",
        command_signal,
    )
    signal.add_argument("symbol", help="Broker symbol, e.g. EURUSD")
    signal.add_argument(
        "timeframe",
        nargs="?",
        default=None,
        help="Entry timeframe (default: SIGNAL_TIMEFRAME from .env)",
    )
    signal.add_argument(
        "--no-store", action="store_true", help="Analyse and explain without writing to the journal"
    )
    signal.add_argument(
        "--sync",
        action="store_true",
        help="Refresh candles from MT5 first (needed for a freshly closed bar to be usable)",
    )
    signal.add_argument("--lots", type=float, default=None, help="Hypothetical lot size for risk evaluation")
    signal.add_argument("--risk-amount", type=float, default=None, help="Target cash risk amount in account currency")
    signal.add_argument("--balance", type=float, default=None, help="Hypothetical account balance (e.g. 10000.0)")
    signal.add_argument("--risk-pct", type=float, default=None, help="Target risk percentage of balance (e.g. 1.0 for 1%%)")

    scan = _command(
        subparsers, "scan", "Scan the configured instruments and score each one", command_scan
    )
    scan.add_argument("--symbols", metavar="LIST", default=None, help="Override SYMBOLS, e.g. EURUSD,XAUUSD")
    scan.add_argument(
        "--sync", action="store_true", help="Refresh stored candles from MT5 before scanning"
    )
    scan.add_argument(
        "--no-store", action="store_true", help="Report without writing signals to the journal"
    )

    watch = _command(
        subparsers,
        "watch",
        "Analyse each new closed candle in a loop (one signal per candle, never repeated)",
        command_watch,
    )
    watch.add_argument("--symbols", metavar="LIST", default=None, help="Override SYMBOLS, e.g. EURUSD,XAUUSD")
    watch.add_argument(
        "--interval", type=int, default=20, help="Seconds between checks (default: 20, minimum 2)"
    )
    watch.add_argument("--once", action="store_true", help="Run a single pass and exit")
    watch.add_argument(
        "--iterations", type=int, default=0, help="Stop after N passes (default: run until Ctrl+C)"
    )
    watch.add_argument("--no-store", action="store_true", help="Report without storing signals")
    watch.add_argument(
        "--sync",
        action="store_true",
        help="Refresh candles from MT5 on each pass (needed for freshly closed bars to be usable)",
    )

    signals = _command(
        subparsers, "signals", "List stored signals from the journal", command_signals
    )
    signals.add_argument("--symbol", metavar="SYMBOL", default=None, help="Filter to one symbol")
    signals.add_argument("--limit", type=int, default=20, help="How many rows to show (default: 20)")
    signals.add_argument(
        "--type", metavar="TYPE", default=None, choices=["BUY", "SELL", "WAIT"], help="Filter by signal type"
    )

    # -- Phase 3: historical backtester -----------------------------------
    backtest = _command(
        subparsers,
        "backtest",
        "Replay historical data through Trend Pullback V1 and evaluate performance",
        command_backtest,
    )
    backtest.add_argument("symbol", help="Broker symbol, e.g. EURUSD")
    backtest.add_argument("timeframe", help=f"Entry timeframe, e.g. M15 (choices: {', '.join(TIMEFRAMES)})")
    backtest.add_argument("--start", required=True, help="Backtest start date (YYYY-MM-DD or YYYY-MM-DD HH:MM)")
    backtest.add_argument("--end", required=True, help="Backtest end date (YYYY-MM-DD or YYYY-MM-DD HH:MM)")
    backtest.add_argument("--initial-balance", type=float, default=None, help="Initial balance (default: 1000.0)")
    backtest.add_argument("--lots", "--lot-size", dest="lots", type=float, default=None, help="Fixed lot size (default: 0.01)")
    backtest.add_argument("--slippage", "--slippage-points", dest="slippage", type=float, default=None, help="Adverse slippage in points (default: 0.0)")
    backtest.add_argument("--commission", type=float, default=None, help="Commission per lot (default: 0.0)")
    backtest.add_argument("--swap", type=float, default=None, help="Swap per lot per night (default: 0.0)")
    backtest.add_argument(
        "--spread-model", default=None, choices=["candle", "none", "fixed", "average"], help="Spread model: 'candle' (default) or 'none'"
    )
    backtest.add_argument("--json", action="store_true", help="Output summary in JSON format")
    backtest.add_argument("--save-report", action="store_true", help="Save the comprehensive text report to a file")
    backtest.add_argument("--report-file", default=None, help="Custom path for report file output")

    bt_all = _command(
        subparsers,
        "backtest-all",
        "Run historical backtest across all configured instruments",
        command_backtest_all,
    )
    bt_all.add_argument("--start", required=True, help="Backtest start date (YYYY-MM-DD or YYYY-MM-DD HH:MM)")
    bt_all.add_argument("--end", required=True, help="Backtest end date (YYYY-MM-DD or YYYY-MM-DD HH:MM)")
    bt_all.add_argument("--timeframe", default="M15", help="Entry timeframe (default: M15)")
    bt_all.add_argument("--symbols", metavar="LIST", default=None, help="Override SYMBOLS, e.g. EURUSD,GBPUSD")
    bt_all.add_argument("--initial-balance", type=float, default=None, help="Initial balance (default: 1000.0)")
    bt_all.add_argument("--lots", "--lot-size", dest="lots", type=float, default=None, help="Fixed lot size (default: 0.01)")
    bt_all.add_argument("--slippage", "--slippage-points", dest="slippage", type=float, default=None, help="Adverse slippage in points (default: 0.0)")
    bt_all.add_argument("--commission", type=float, default=None, help="Commission per lot (default: 0.0)")
    bt_all.add_argument("--swap", type=float, default=None, help="Swap per lot per night (default: 0.0)")
    bt_all.add_argument(
        "--spread-model", default=None, choices=["candle", "none", "fixed", "average"], help="Spread model: 'candle' or 'none'"
    )
    bt_all.add_argument("--json", action="store_true", help="Output summary in JSON format")
    bt_all.add_argument("--save-report", action="store_true", help="Save individual reports to disk")

    bts = _command(
        subparsers,
        "backtests",
        "List historical backtest runs recorded in the database",
        command_backtests,
    )
    bts.add_argument("--symbol", metavar="SYMBOL", default=None, help="Filter to one symbol")
    bts.add_argument("--limit", type=int, default=20, help="How many runs to show (default: 20)")

    bt_report = _command(
        subparsers,
        "backtest-report",
        "View comprehensive report for a stored backtest run",
        command_backtest_report,
    )
    bt_report.add_argument("uuid", help="Run UUID")
    bt_report.add_argument("--report-file", default=None, help="Save report to file")

    bt_trades = _command(
        subparsers,
        "backtest-trades",
        "List simulated trades for a stored backtest run",
        command_backtest_trades,
    )
    bt_trades.add_argument("uuid", help="Run UUID")
    bt_trades.add_argument("--limit", type=int, default=None, help="Max trades to show (default: all)")

    # -- Phase 4: adaptive learning & signal performance memory -----------
    l_status = _command(
        subparsers,
        "learning-status",
        "Display Phase 4 signal memory, model status, and drift summary",
        command_learning_status,
    )
    l_status.add_argument("--json", action="store_true", help="Output summary in JSON format")

    l_update = _command(
        subparsers,
        "learning-update",
        "Evaluate pending signal outcomes against subsequent market candles",
        command_learning_update,
    )
    l_update.add_argument("--limit", type=int, default=None, help="Max pending signals to evaluate")

    _command(
        subparsers,
        "learning-report",
        "Generate statistical reliability report across historical signals",
        command_learning_report,
    )

    _command(
        subparsers,
        "learning-train",
        "Train candidate statistical probability calibrator on historical outcomes",
        command_learning_train,
    )

    l_validate = _command(
        subparsers,
        "learning-validate",
        "Run chronological walk-forward validation against baseline",
        command_learning_validate,
    )
    l_validate.add_argument("model_uuid", nargs="?", default=None, help="Model UUID to validate (default: newest candidate)")

    _command(
        subparsers,
        "learning-models",
        "List all statistical learning models and their lifecycle states",
        command_learning_models,
    )

    l_promote = _command(
        subparsers,
        "learning-promote",
        "Promote a validated model candidate to ACTIVE",
        command_learning_promote,
    )
    l_promote.add_argument("model_uuid", help="Validated Model UUID to promote")

    l_rollback = _command(
        subparsers,
        "learning-rollback",
        "Rollback to a previously validated model version",
        command_learning_rollback,
    )
    l_rollback.add_argument("model_uuid", help="Target Model UUID to restore")
    l_rollback.add_argument("--reason", default="Operator rollback", help="Reason for rollback")

    _command(
        subparsers,
        "learning-drift",
        "Monitor concept and performance drift over recent signals",
        command_learning_drift,
    )

    # -- Phase 5: production readiness & monitoring -----------------------
    preflight = _command(
        subparsers,
        "preflight",
        "Perform comprehensive system preflight checks before live monitoring",
        command_preflight,
    )
    preflight.add_argument("--json", action="store_true", help="Output preflight report as JSON")
    preflight.add_argument("--no-mt5", action="store_true", help="Skip live MT5 terminal check (dry-run)")

    status = _command(
        subparsers,
        "status",
        "Display unified operational and subsystem health status",
        command_status,
    )
    status.add_argument("--json", action="store_true", help="Output status report as JSON")

    monitor = _command(
        subparsers,
        "monitor",
        "Run production multi-symbol closed-candle live monitoring loop",
        command_monitor,
    )
    monitor.add_argument("--symbols", metavar="LIST", default=None, help="Override SYMBOLS, e.g. EURUSD,GBPUSD")
    monitor.add_argument("--interval", type=int, default=10, help="Polling interval in seconds (default: 10)")
    monitor.add_argument("--once", action="store_true", help="Run one pass and exit")
    monitor.add_argument("--iterations", type=int, default=0, help="Stop after N cycles (default: run continuously)")
    monitor.add_argument("--no-alert", action="store_true", help="Disable audio/beep alerts on actionable signals")
    monitor.add_argument("--no-sync", action="store_true", help="Skip MT5 refresh; monitor local DB candles only")

    perf = _command(
        subparsers,
        "performance",
        "Display historical signal outcome performance and expectancy metrics",
        command_performance,
    )
    perf.add_argument("--symbol", metavar="SYMBOL", default=None, help="Filter by symbol")
    perf.add_argument("--timeframe", metavar="TF", default=None, help="Filter by timeframe")
    perf.add_argument("--json", action="store_true", help="Output performance report as JSON")

    rep = _command(
        subparsers,
        "report",
        "Generate comprehensive system status and signal outcome report",
        command_report,
    )
    rep.add_argument("--report-file", default=None, help="Save report to file path")
    rep.add_argument("--json", action="store_true", help="Output report as JSON")

    # -- Phase 6: desktop dashboard and visual controls -------------------
    dash = _command(
        subparsers,
        "dashboard",
        "Launch the QuantDeck desktop trading terminal and visual controls",
        command_dashboard,
    )
    dash.add_argument("--web", action="store_true", help="Launch the optional browser-based Streamlit dashboard")

    gui = _command(
        subparsers,
        "gui",
        "Alias for dashboard: launch the desktop trading terminal",
        command_dashboard,
    )
    gui.add_argument("--web", action="store_true", help="Launch the optional browser-based Streamlit dashboard")

    return parser


# ===========================================================================
# Shared setup
# ===========================================================================
def load_config(args: argparse.Namespace) -> Config:
    config = Config.load(args.env_file)
    if args.log_level:
        config = replace(config, log_level=args.log_level.upper())
    return config


def open_database(config: Config) -> tuple[Database, Repositories]:
    """Open (creating if needed) the SQLite database and ensure the schema."""
    db = Database(config.database_path)
    db.connect()
    create_schema(db)
    return db, Repositories.create(db)


def print_line(text: str = "") -> None:
    print(text)


#: Embellishments used by the signal explanation, with ASCII fallbacks.
#:
#: Found by live testing: a Windows console defaults to cp1252, which cannot
#: encode these at all, so printing the first real signal raised
#: ``UnicodeEncodeError: 'charmap' codec can't encode character '\u2713'`` and the
#: whole command died. The marks are kept because they are genuinely readable in
#: a UTF-8 terminal, and substituted only where the console cannot represent them.
_EXPLANATION_MARKS: tuple[tuple[str, str], ...] = (
    ("\u2713", "OK"),  # check mark
    ("\u2717", "XX"),  # ballot X
    ("\u26a0", "!"),  # warning sign
    ("\u2026", "--"),  # horizontal ellipsis
)


def _console_safe(text: str) -> str:
    """Substitute explanation marks the current output encoding cannot encode."""
    encoding = getattr(sys.stdout, "encoding", None) or "ascii"
    for mark, fallback in _EXPLANATION_MARKS:
        try:
            mark.encode(encoding)
        except (UnicodeEncodeError, LookupError):
            text = text.replace(mark, fallback)
    return text


def _make_stdout_resilient() -> None:
    """Stop an unencodable character from ever killing a command.

    ``errors=\'replace\'`` is a backstop: a stray character becomes ``?`` rather
    than a traceback and a non-zero exit. The readable substitutions above are
    what actually runs in normal use.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):  # pragma: no cover - detached streams
                pass


def print_header(title: str) -> None:
    print()
    print(title)
    print("-" * len(title))


# ===========================================================================
# Commands
# ===========================================================================
def command_health(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    connection = MT5Connection(config)
    try:
        report = HealthService(config, connection, db).check()
    finally:
        connection.shutdown()
    render_health(report)
    return report.exit_code()


def render_health(report: HealthReport) -> None:
    print()
    print(f"{report.app_name} Health Check")
    print("=" * (len(report.app_name) + 13))
    print(f"Checked At:          {format_utc(report.checked_at, suffix=True)}")

    if report.mt5_ok:
        terminal = report.terminal
        account = report.account
        print("MT5 Connection:      OK")
        print(f"Terminal:            {terminal.name if terminal else '-'}")
        print(f"Broker:              {(terminal.company if terminal else None) or '-'}")
        print(f"Server:              {(account.server if account else None) or '-'}")
        if account is not None:
            leverage = f"1:{account.leverage}" if account.leverage else "-"
            print(
                f"Account:             {account.login} "
                f"({account.trade_mode_name or '-'}, {account.currency or '-'}, {leverage})"
            )
        else:
            print("Account:             -")
        print(f"Trade Mode:          {(account.trade_mode_name if account else None) or '-'}")
        print(f"Margin Mode:         {(account.margin_mode_name if account else None) or '-'}")
        print(f"Trade Allowed:       {account.trade_allowed if account else '-'}")
        print(f"Terminal Build:      {(terminal.build if terminal else None) or '-'}")
        if report.symbols_available is not None:
            print(f"Symbols Available:   {report.symbols_available}")
        if report.missing_symbols:
            print(f"Missing Symbols:     {', '.join(report.missing_symbols)}")
            print("                     (not offered by this broker - see 'python main.py symbols')")
    else:
        print("MT5 Connection:      FAILED")
        print()
        print("Error:")
        print(report.mt5_error or "unknown MT5 error")

    print()
    if report.database_ok:
        print("Database:            OK")
        print(f"Database Path:       {report.database_path}")
        print(f"Schema Version:      {report.schema_version}")
        print(f"Integrity Check:     {report.integrity}")
        print(f"Symbols Stored:      {report.stored_symbols}")
        print(f"Candle Records:      {report.candle_rows:,}")
        print(f"Tick Snapshots:      {report.tick_rows}")
        print(f"Sync Runs Recorded:  {report.sync_runs}")
    else:
        print("Database:            FAILED")
        print(f"Database Path:       {report.database_path}")
        print()
        print("Error:")
        print(report.database_error or "unknown database error")

    print()
    print(f"Status:              {report.status}")


def command_symbols(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    connection = MT5Connection(config)
    try:
        connection.initialize()
        service = SymbolService(connection)

        if args.all or args.group or args.search:
            rows = service.discover(args.group)
            if args.search:
                needle = args.search.upper()
                rows = [row for row in rows if needle in row.symbol.upper()]
            rows = sorted(rows, key=lambda row: row.symbol)[: max(1, args.limit)]
            if not rows:
                print("No symbols matched.")
                return EXIT_OK
            stored = repos.symbols.upsert_many(asdict(row) for row in rows)
            print_header(f"Broker symbols ({len(rows)} shown, {stored} stored)")
            print(format_symbol_table(rows))
            return EXIT_OK

        # Default: validate exactly the symbols configured in .env.
        resolutions = service.resolve_many(config.symbols)
        found = [r for r in resolutions if r.ok]
        missing = [r for r in resolutions if not r.ok]

        print_header("Configured symbols")
        if found:
            repos.symbols.upsert_many(asdict(r.details) for r in found if r.details)
            print(format_symbol_table([r.details for r in found if r.details]))
        print()
        print(f"Validated: {len(found)}/{len(resolutions)} configured symbol(s).")

        if missing:
            print()
            print("NOT FOUND AT THIS BROKER:")
            for resolution in missing:
                print(f"  {resolution.requested}: {resolution.error}")
                if resolution.suggestions:
                    print(f"      close matches: {', '.join(resolution.suggestions)}")
            print()
            print("QuantDeck never substitutes a different symbol: update SYMBOLS in .env")
            print("with the exact broker symbol names shown above if one of them is correct.")
            return EXIT_MT5
        return EXIT_OK
    finally:
        connection.shutdown()


def command_tick(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    connection = MT5Connection(config)
    try:
        connection.initialize()
        symbols = SymbolService(connection)
        resolution = symbols.resolve(args.symbol)
        if not resolution.ok or resolution.details is None:
            print(f"Symbol {resolution.requested!r} is not available at this broker.")
            if resolution.suggestions:
                print(f"Close matches: {', '.join(resolution.suggestions)}")
            print("Specify the exact broker symbol, e.g. 'python main.py tick EURUSDm'.")
            return EXIT_MT5

        details = resolution.details
        market = MarketDataService(connection, config)
        snapshot = market.fetch_tick(details.symbol)

        print()
        print(details.symbol)
        print("-" * len(details.symbol))
        print(f"Description:  {details.description or '-'}")
        print(f"Time:         {format_utc(snapshot.timestamp, suffix=True)}")
        if snapshot.time_msc is not None:
            print(f"Time (ms):    {snapshot.time_msc}")
        print(f"Bid:          {snapshot.bid if snapshot.bid is not None else '-'}")
        print(f"Ask:          {snapshot.ask if snapshot.ask is not None else '-'}")
        spread = snapshot.spread
        spread_points = snapshot.spread_in_points(details.point)
        print(f"Spread:       {spread if spread is not None else '-'}"
              + (f"  ({spread_points:g} points)" if spread_points is not None else ""))
        print(f"Last:         {snapshot.last if snapshot.last is not None else '-'}")
        print(f"Volume:       {snapshot.volume if snapshot.volume is not None else '-'}")
        print(f"Volume Real:  {snapshot.volume_real if snapshot.volume_real is not None else '-'}")
        print(f"Flags:        {snapshot.flags if snapshot.flags is not None else '-'}")
        print(f"Received At:  {format_utc(snapshot.received_at, suffix=True)}")

        if args.store:
            repos.ticks.save(details.symbol, asdict(snapshot))
            pruned = repos.ticks.prune(details.symbol, keep=args.keep)
            print()
            print(
                f"Stored snapshot (kept newest {max(0, args.keep)}; "
                f"{pruned} older row(s) pruned)."
            )
        return EXIT_OK
    finally:
        connection.shutdown()


def command_sync_history(
    args: argparse.Namespace, config: Config, db: Database, repos: Repositories
) -> int:
    symbols = None
    if args.symbols:
        symbols = parse_symbols(args.symbols, key="--symbols")
    timeframes = None
    if args.timeframes:
        timeframes = parse_timeframes(args.timeframes, key="--timeframes")

    connection = MT5Connection(config)
    try:
        connection.initialize()
        service = HistoryService(
            config,
            SymbolService(connection),
            MarketDataService(connection, config),
            repos,
        )
        results = service.sync_all(symbols=symbols, timeframes=timeframes, full=args.full)
    finally:
        connection.shutdown()

    render_sync_results(results)
    failures = [result for result in results if result.status == STATUS_FAILED]
    if not failures:
        return EXIT_OK
    # Every combination failing points at MT5 itself; a subset failing is a
    # per-symbol problem the run already recorded and logged.
    return EXIT_MT5 if len(failures) == len(results) else EXIT_ERROR


def render_sync_results(results: Sequence[SyncResult]) -> None:
    print_header(f"History sync results ({len(results)} symbol/timeframe combination(s))")
    for result in results:
        print(result.describe())

    print()
    print(f"Received:  {sum(r.rows_received for r in results):,} candle(s)")
    print(f"Inserted:  {sum(r.rows_inserted for r in results):,}")
    print(f"Updated:   {sum(r.rows_updated for r in results):,}")
    print(f"Unchanged: {sum(r.rows_unchanged for r in results):,}")
    print(f"Rejected:  {sum(r.rows_rejected for r in results):,}")
    print(f"Unexpected gaps: {sum(r.unexpected_gaps for r in results)}")

    failed = [result for result in results if result.status == STATUS_FAILED]
    if failed:
        print()
        print("FAILURES:")
        for result in failed:
            print(f"  {result.symbol} {result.timeframe}: {result.error}")

    dropped = [result for result in results if result.status == STATUS_PARTIAL]
    if dropped:
        print()
        print("COMPLETED WITH DROPPED ROWS (retrieved candles that were NOT stored):")
        for result in dropped:
            print(
                f"  {result.symbol} {result.timeframe}: "
                f"rejected={result.rows_rejected} discarded={result.rows_discarded}"
            )
        print("  These runs are recorded as 'partial' in data_sync_runs.")
    print()
    print(f"Total time: {format_duration(sum(r.duration_seconds for r in results))}")


def command_candles(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    timeframe = _valid_timeframe_or_error(args.timeframe)
    if isinstance(timeframe, int):
        return timeframe

    symbol = args.symbol.strip().upper()
    rows = repos.candles.latest_candles(symbol, timeframe, limit=max(1, args.limit))
    if not rows:
        print(f"No stored candles for {symbol} {timeframe}.")
        print("Run 'python main.py sync-history' first.")
        return EXIT_OK

    digits = _digits_for(repos, symbol)
    print_header(f"{symbol} {timeframe} - {len(rows)} most recent stored candle(s)")
    print(
        f"{'TIMESTAMP (UTC)':<20} {'OPEN':>{digits + 4}} {'HIGH':>{digits + 4}} "
        f"{'LOW':>{digits + 4}} {'CLOSE':>{digits + 4}} {'TICKVOL':>10} {'SPREAD':>8}"
    )
    for row in rows:
        print(
            f"{format_utc(row.timestamp):<20} "
            f"{row.open:>{digits + 4}.{digits}f} {row.high:>{digits + 4}.{digits}f} "
            f"{row.low:>{digits + 4}.{digits}f} {row.close:>{digits + 4}.{digits}f} "
            f"{row.tick_volume:>10,} {row.spread:>8}"
        )
    print()
    print(f"Range: {format_utc(rows[0].timestamp)} -> {format_utc(rows[-1].timestamp)} UTC")
    return EXIT_OK


def command_gaps(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    timeframe = _valid_timeframe_or_error(args.timeframe)
    if isinstance(timeframe, int):
        return timeframe

    symbol = args.symbol.strip().upper()
    total = repos.candles.count(symbol, timeframe)
    if total == 0:
        print(f"No stored candles for {symbol} {timeframe}. Nothing to analyse.")
        return EXIT_OK

    timestamps = repos.candles.timestamps(symbol, timeframe)
    if args.limit:
        timestamps = timestamps[-max(2, args.limit) :]

    gaps = find_gaps(timestamps, timeframe)
    gap_count, unexpected_count, missing_bars = summarize_gaps(gaps)
    unexpected_bars = unexpected_missing_bars(gaps)

    print_header(f"{symbol} {timeframe} - missing candle analysis")
    print(f"Candles analysed:      {len(timestamps):,} of {total:,} stored")
    print(f"Analysed range:        {format_utc(timestamps[0])} -> {format_utc(timestamps[-1])} UTC")
    print(f"Gaps found:            {gap_count}")
    print(f"Expected closures:     {gap_count - unexpected_count}")
    print(f"Unexpected gaps:       {unexpected_count}")
    print(f"Missing bars (total):  {missing_bars:,}  (includes normal market closures)")
    print(f"Missing bars (real):   {unexpected_bars:,}  (NOT explained by a closure)")

    if unexpected_count:
        print()
        print("UNEXPECTED GAPS (investigate these):")
        for gap in gaps:
            if gap.unexpected:
                print(f"  {gap.describe()}")
    recurring = [gap for gap in gaps if gap.recurring_break]
    if recurring:
        print()
        print(
            "RECURRING BREAKS (a shape that repeats on many days, so probably a "
            "scheduled session break rather than lost data - verify once, then ignore):"
        )
        for gap in recurring:
            print(f"  {gap.describe()}")
    if args.all and gap_count:
        print()
        print("ALL GAPS:")
        for gap in gaps:
            print(f"  {gap.describe()}")
    if not unexpected_count and gap_count:
        print()
        print("Every gap is a normal FX weekend market closure.")

    print()
    print("Assumptions: the FX week closes Friday at/after 20:00 UTC, is closed")
    print("Saturday, and reopens Sunday at/after 22:00 UTC. Those hours are the")
    print("measured schedule of this broker, not the textbook one. Holidays and")
    print("broker-specific closures are deliberately NOT assumed, so they are")
    print("reported as unexpected - verify before treating them as corruption.")
    print("A gap shape that repeats on 5 or more distinct days is reported as a")
    print("recurring break instead, because a scheduled session break is not")
    print("missing data and reporting one per day would bury the real holes.")
    return EXIT_OK


def command_db_status(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    print_header("Database status")
    print(f"Path:            {config.database_path}")
    print(f"File exists:     {config.database_path.exists()}")
    size = db.file_size_bytes()
    print(f"Size:            {f'{size:,} bytes' if size is not None else '-'}")
    print(f"Schema version:  {get_schema_version(db) or SCHEMA_VERSION} (expected {SCHEMA_VERSION})")
    print(f"Integrity:       {db.integrity_check()}")
    print(f"Tables:          {', '.join(db.table_names())}")

    print()
    print("Symbols:")
    print(f"  {repos.symbols.count()}")

    print()
    print("Candle records:")
    summary = repos.candles.summary()
    if not summary:
        print("  (none)")
    else:
        for row in summary:
            print(
                f"  {row['symbol']:<12} {row['timeframe']:<5} {row['candles']:>9,}"
                f"   {row['first_timestamp']} -> {row['last_timestamp']} UTC"
            )

    print()
    print("Latest candle:")
    latest = repos.candles.latest_overall()
    if latest is None:
        print("  (none)")
    else:
        print(f"  {latest['symbol']} {latest['timeframe']} at {latest['timestamp']} UTC")

    print()
    print("Candle freshness (is the newest bar usable for a signal?):")
    settings = config.signal
    now = utc_now()
    for symbol in config.symbols:
        timeframe = settings.signal_timeframe
        # The engine anchors to the newest bar that has CLOSED, not the newest bar
        # stored: the one still forming is excluded by design. Reporting the wrong
        # one of those two would make every healthy database look broken.
        recent = repos.candles.latest_candles(symbol, timeframe, limit=10)
        closed_bars = [row for row in recent if candle_close_time(row.timestamp, timeframe) <= now]
        if not closed_bars:
            print(f"  {symbol:<12} {timeframe:<5} no closed bar stored yet")
            continue

        # latest_candles() returns a window oldest-first, so the newest closed bar
        # is the last element of the filtered window.
        entry = closed_bars[-1]
        closes = candle_close_time(entry.timestamp, timeframe)
        synced = repos.sync_runs.last_successful_completion(symbol, timeframe)
        if synced is None:
            verdict = "unconfirmed (no sync record)"
        elif synced >= closes:
            verdict = "final"
        else:
            verdict = "STALE - run sync-history"
        print(
            f"  {symbol:<12} {timeframe:<5} entry bar {format_utc(entry.timestamp)} UTC "
            f"(closed {format_utc(closes)} UTC) | last sync "
            f"{format_utc(synced) if synced else '<none>'} UTC -> {verdict}"
        )
    print(
        "  The entry bar is the newest bar that has closed; a bar still forming is not"
    )
    print("  used. A closed bar is only usable once a sync has read it after it closed,")
    print("  because a bar captured while forming holds a partial close. See README 11.")

    print()
    print("Tick snapshots:")
    print(f"  {repos.ticks.count()}")

    print()
    print("Sync runs:")
    if not repos.sync_runs.count():
        print("  (none)")
    else:
        for row in repos.sync_runs.status_counts():
            print(f"  {row['status']:<10} {row['runs']:>6}")

    print()
    print("Signals:")
    if not repos.signals.count():
        print("  (none)")
    else:
        for row in repos.signals.type_counts():
            print(f"  {row['signal_type']:<10} {row['signals']:>6}")
        for row in repos.signals.status_counts():
            print(f"  {row['status']:<10} {row['signals']:>6}")

    healthy = db.integrity_check() == "ok"
    print()
    print(f"Database Status: {'OK' if healthy else 'CORRUPT'}")
    return EXIT_OK if healthy else EXIT_DATABASE


def command_init_db(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    print(f"Database ready: {config.database_path}")
    print(f"Schema version: {get_schema_version(db) or SCHEMA_VERSION}")
    print(f"Tables:         {', '.join(db.table_names())}")
    return EXIT_OK


# ===========================================================================
# Phase 2 - signal engine commands
# ===========================================================================
def _settings_for_timeframe(config: Config, requested: str | None) -> StrategySettings:
    """Strategy settings with the entry timeframe optionally overridden.

    If the requested timeframe is also configured as a context timeframe it is
    removed from the context list, because analysing a timeframe against itself
    is not a higher-timeframe check - it would double-count one view and inflate
    the score.
    """
    settings = config.signal
    if not requested:
        return settings

    timeframe = normalize_timeframe(requested)
    context = tuple(name for name in settings.context_timeframes if name != timeframe)
    updated = replace(settings, signal_timeframe=timeframe, context_timeframes=context)
    updated.validate()
    return updated


def _analysis_lines(analysis: TimeframeAnalysis, settings: StrategySettings) -> list[str]:
    """Render one timeframe's full analysis from its calculated values."""
    snapshot = analysis.snapshot
    lines: list[str] = []

    def value(number: float | None, fmt: str = ".5f") -> str:
        return "-" if number is None else format(number, fmt)

    lines.append(f"  EMA_fast({settings.ema_fast})   {value(snapshot.ema_fast)}")
    lines.append(f"  EMA_slow({settings.ema_slow})   {value(snapshot.ema_slow)}")
    lines.append(f"  EMA_long({settings.ema_long})  {value(snapshot.ema_long)}")
    lines.append(f"  EMA stack       {snapshot.ema_stack}")
    lines.append(f"  RSI({settings.rsi_period})        {value(snapshot.rsi, '.2f')}")
    lines.append(f"  MACD            {value(snapshot.macd)}")
    lines.append(f"  MACD signal     {value(snapshot.macd_signal)}")
    lines.append(f"  MACD histogram  {value(snapshot.macd_histogram)}")
    lines.append(
        f"  ATR({settings.atr_period})        {value(snapshot.atr)} "
        f"({value(snapshot.atr_percent, '.3f')}% of price)"
    )
    lines.append(
        f"  ADX({settings.adx_period})        {value(snapshot.adx, '.2f')} "
        f"(+DI {value(snapshot.plus_di, '.2f')} / -DI {value(snapshot.minus_di, '.2f')})"
    )
    lines.append(
        f"  Tick volume     {snapshot.tick_volume:,} "
        f"({value(snapshot.volume_ratio, '.2f')}x recent average)"
    )
    lines.append(f"  Real volume     {snapshot.real_volume:,}")
    lines.append(f"  Spread          {snapshot.spread} point(s)")
    lines.append("")
    lines.append(f"  TREND       {analysis.trend.label or 'unavailable'}")
    lines.append(f"  MOMENTUM    {analysis.momentum.bias} ({'; '.join(analysis.momentum.describe())})")
    lines.append(f"  VOLATILITY  {analysis.volatility.describe()}")
    lines.append(f"  STRUCTURE   {analysis.structure.describe()}")
    for line in analysis.levels.describe():
        lines.append(f"  LEVELS      {line}")

    if not analysis.history.ok:
        lines.append(f"  WARNING     {analysis.history.describe()}")
    return lines


def command_indicators(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    timeframe = _valid_timeframe_or_error(args.timeframe)
    if isinstance(timeframe, int):
        return timeframe

    symbol = args.symbol.strip().upper()
    settings = config.signal

    limit = settings.min_bars_required() + settings.swing_lookback * 4
    rows = repos.candles.latest_candles(symbol, timeframe, limit=limit)
    if not rows:
        print(f"No stored candles for {symbol} {timeframe}.")
        print("Run 'python main.py sync-history' first.")
        return EXIT_OK

    frame = frame_from_candle_rows(rows)
    closed = closed_candles(frame, timeframe, utc_now())
    if closed.empty:
        print(f"{symbol} {timeframe}: the newest stored candle is still forming.")
        print("Indicators are only reported for closed candles. Try again after it closes.")
        return EXIT_OK

    analysis = analyze_timeframe(timeframe, closed, settings)

    print_header(f"{symbol} {timeframe} - indicators on the last closed candle")
    print(f"Candle:      {format_utc(analysis.snapshot.timestamp)} UTC")
    print(f"Closed at:   {format_utc(candle_close_time(analysis.snapshot.timestamp, timeframe))} UTC")
    print(f"Open/High/Low/Close: {analysis.snapshot.open:.5f} / {analysis.snapshot.high:.5f} / "
          f"{analysis.snapshot.low:.5f} / {analysis.snapshot.close:.5f}")
    print(f"History:     {describe_frame(closed, timeframe)}")
    print()
    for line in _analysis_lines(analysis, settings):
        print(line)
    return EXIT_OK


def render_signal(outcome: SignalOutcome, settings: StrategySettings) -> None:
    """Print a decision's full explanation plus where it went."""
    if outcome.decision is None:
        print(f"{outcome.symbol}: {outcome.error}")
        return

    print()
    for line in outcome.decision.explanation_lines:
        print(_console_safe(line))

    print()
    if outcome.stored and outcome.created:
        print(f"Stored: signal row #{outcome.row_id} written to the journal.")
    elif outcome.stored:
        print(
            f"Stored: a signal for this candle already existed (row #{outcome.row_id}); "
            "the stored snapshot is unchanged."
        )
    elif outcome.decision.signal_type == SIGNAL_WAIT:
        print(
            "Not stored: WAIT decisions are only archived when STORE_WAIT_SIGNALS is on "
            "(see the Phase 2 documentation in README.md). The analysis above is "
            "complete either way."
        )
    else:
        print("Not stored (--no-store).")

    if outcome.learned_assessment is not None:
        la = outcome.learned_assessment
        print()
        print("-" * 74)
        print("PHASE 4: STATISTICAL EVIDENCE ASSESSMENT")
        print("-" * 74)
        print(f"Market Regime    : {la.regime.value}")
        print(f"Evidence Status  : {la.evidence_status.value}")
        if la.estimated_probability is not None:
            print(f"Est. Probability : {la.estimated_probability * 100:.1f}%")
        else:
            print(f"Est. Probability : PROBABILITY UNAVAILABLE - {la.evidence_status.value}")
        if la.model_version:
            print(f"Model Version    : {la.model_version}")
        if la.sample_size > 0:
            ci_str = (
                f"[{la.ci_lower * 100:.1f}%, {la.ci_upper * 100:.1f}%]"
                if la.ci_lower is not None and la.ci_upper is not None
                else "-"
            )
            print(f"Sample Size (N)  : {la.sample_size} (95% Wilson CI: {ci_str})")
        for note in la.reliability_notes:
            print(f"* {note}")
        print(f"Disclaimer       : {la.disclaimer}")
        print("-" * 74)


def _instrument_spec_for(repos: Repositories, symbol: str) -> InstrumentSpec:
    sym_row = repos.symbols.get(symbol)
    return spec_from_symbol_row(sym_row, symbol)


def render_risk_assessment(ra: RiskAssessment) -> None:
    print()
    print("-" * 74)
    print("PHASE 5: RISK & DECISION SUPPORT (MANUAL EXECUTION)")
    print("-" * 74)
    print(f"Symbol & Direction : {ra.symbol} {ra.direction}")
    print(f"Reference Entry    : {ra.reference_entry:.5f} (informational reference price)")
    print(f"Stop Loss          : {ra.stop_loss:.5f} ({ra.stop_distance_points:g} pts / {ra.stop_distance_pips:.1f} pips)")
    print(f"Take Profit        : {ra.take_profit:.5f} ({ra.target_distance_points:g} pts / {ra.target_distance_pips:.1f} pips)")
    print(f"Risk / Reward Ratio: 1 : {ra.risk_reward:.2f}")
    print()
    print(f"Recommended Volume : {ra.effective_lots:.2f} lots (Broker constraints: min={ra.volume_min}, max={ra.volume_max}, step={ra.volume_step})")
    print(f"Monetary Risk      : ${ra.monetary_risk:.2f} {ra.account_currency}")
    print(f"Monetary Reward    : ${ra.monetary_reward:.2f} {ra.account_currency}")
    if ra.risk_percent_of_balance is not None:
        print(f"Account Risk %     : {ra.risk_percent_of_balance:.2f}% of balance")
    if ra.spread_points > 0:
        spread_cost_str = f" (${ra.spread_cost_estimate:.2f})" if ra.spread_cost_estimate else ""
        print(f"Market Spread      : {ra.spread_points:g} pts{spread_cost_str} ({ra.spread_to_stop_ratio*100:.1f}% of stop)")
    if ra.warnings:
        print()
        print("RISK WARNINGS:")
        for w in ra.warnings:
            print(f"  [!] {w}")
    print()
    print(f"NOTICE: {ra.disclaimer}")
    print("-" * 74)


def _render_stored_signal(row: Any, repos: Repositories, args: argparse.Namespace) -> int:
    symbol = str(row["symbol"])
    timeframe = str(row["timeframe"])
    direction = str(row["signal_type"])
    score = row["signal_score"]
    candle_ts = row["candle_timestamp"]
    gen_at = row["generated_at"]
    status = row["status"]

    print_header(f"Stored Signal: {row['uuid']}")
    print(f"Symbol & Timeframe   : {symbol} {timeframe}")
    print(f"Signal Type / Dir    : {direction} (Score: {score}/100)")
    print(f"Candle Timestamp     : {candle_ts} UTC")
    print(f"Decision Recorded At : {gen_at} UTC")
    print(f"Strategy Version     : {row['strategy_name']} {row['strategy_version']}")
    print(f"Lifecycle Status     : {status}")
    print()

    print("Price Plan (at decision time):")
    ref_entry = row["reference_entry_price"]
    sl = row["stop_loss"]
    tp = row["take_profit"]
    rr = row["risk_reward_ratio"]
    print(f"  Reference Entry    : {ref_entry if ref_entry is not None else '-'}")
    print(f"  Stop Loss          : {sl if sl is not None else '-'}")
    print(f"  Take Profit        : {tp if tp is not None else '-'}")
    rr_str = f"1 : {float(rr):.2f}" if rr is not None else "-"
    print(f"  Risk / Reward Ratio: {rr_str}")
    print()

    print("Indicator Snapshot (at decision time):")
    print(f"  RSI: {row['rsi']} | ATR: {row['atr']} | ADX: {row['adx']}")
    print(f"  EMA20: {row['ema20']} | EMA50: {row['ema50']} | EMA200: {row['ema200']}")
    print(f"  MACD: {row['macd']} (Signal: {row['macd_signal']}, Hist: {row['macd_histogram']})")
    print(f"  Trends: M15={row['m15_trend']} | H1={row['h1_trend']} | H4={row['h4_trend']}")
    print(f"  Structure: {row['market_structure']}")
    if row["explanation"]:
        print()
        print("Decision Explanation:")
        print(row["explanation"])

    # If reference entry and SL exist, compute risk assessment
    if ref_entry is not None and sl is not None and tp is not None:
        spec = _instrument_spec_for(repos, symbol)
        from app.signals.models import RiskPlan, SignalDecision
        plan = RiskPlan(
            direction=direction,
            reference_entry=float(ref_entry),
            stop_loss=float(sl),
            take_profit=float(tp),
            risk=abs(float(ref_entry) - float(sl)),
            reward=abs(float(ref_entry) - float(tp)),
            risk_reward=float(rr) if rr is not None else 1.5,
            atr=float(row["atr"] or 0.0),
            stop_distance_atr=1.5,
            room_r=2.0,
            valid=True,
        )
        ra = compute_risk_assessment(
            plan,
            spec,
            lots=getattr(args, "lots", None),
            risk_amount=getattr(args, "risk_amount", None),
            account_balance=getattr(args, "balance", None),
            risk_pct=getattr(args, "risk_pct", None),
        )
        render_risk_assessment(ra)

    return EXIT_OK


def command_signal(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    target = args.symbol.strip()
    stored_signal = repos.signals.get_by_uuid(target)
    if stored_signal is not None:
        return _render_stored_signal(stored_signal, repos, args)

    symbol = target.upper()
    settings = _settings_for_timeframe(config, args.timeframe)

    if args.sync:
        _sync_before_scan(config, [symbol], settings, repos)

    service = SignalService(config, settings, repos)

    outcome = service.analyse(symbol, persist=not args.no_store)
    print_header(f"{symbol} {settings.signal_timeframe} - signal")
    render_signal(outcome, settings)

    # Phase 5: Risk & Decision Support
    if outcome.decision is not None and outcome.decision.plan is not None and outcome.decision.plan.valid:
        spec = _instrument_spec_for(repos, symbol)
        spread_pts = 0.0
        if getattr(outcome, "context", None) is not None and outcome.context.entry is not None:
            spread_val = outcome.context.entry.snapshot.spread
            if spread_val is not None:
                spread_pts = float(spread_val) * spec.point
        elif outcome.decision.context_snapshot:
            entry_dict = outcome.decision.context_snapshot.get("entry")
            if isinstance(entry_dict, dict) and entry_dict.get("spread") is not None:
                spread_pts = float(entry_dict["spread"]) * spec.point
        ra = compute_risk_assessment(
            outcome.decision,
            spec,
            lots=getattr(args, "lots", None),
            risk_amount=getattr(args, "risk_amount", None),
            account_balance=getattr(args, "balance", None),
            risk_pct=getattr(args, "risk_pct", None),
            spread_points=spread_pts,
        )
        render_risk_assessment(ra)

    return EXIT_OK if outcome.ok else EXIT_ERROR


def command_scan(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    settings = config.signal
    symbols = (
        parse_symbols(args.symbols, key="--symbols") if args.symbols else config.symbols
    )

    if args.sync:
        _sync_before_scan(config, symbols, settings, repos)

    service = SignalService(config, settings, repos)
    outcomes = service.scan(symbols, persist=not args.no_store)

    print_header(f"{config.app_name} Market Scan - {settings.signal_timeframe}")
    print(
        f"{'SYMBOL':<10} {'SIGNAL':<7} {'SCORE':>5}  {'DIR':<6} {'CANDLE (UTC)':<17} "
        f"{'ENTRY':>12} {'STOP':>12} {'TARGET':>12}  NOTE"
    )
    for outcome in outcomes:
        if not outcome.ok or outcome.decision is None:
            print(f"{outcome.symbol:<10} {'ERROR':<7} {'-':>5}  {'-':<6} {'-':<17} {'-':>12} {'-':>12} {'-':>12}  {outcome.error}")
            continue
        decision = outcome.decision
        plan = decision.plan
        entry = "-" if plan is None or not plan.valid else f"{plan.reference_entry:.5f}"
        stop = "-" if plan is None or not plan.valid else f"{plan.stop_loss:.5f}"
        target = "-" if plan is None or not plan.valid else f"{plan.take_profit:.5f}"
        note = "stored" if outcome.created else ("already stored" if outcome.stored else "not stored")
        print(
            f"{outcome.symbol:<10} {decision.signal_type:<7} {decision.score:>5}  "
            f"{(decision.direction or '-'):<6} "
            f"{decision.candle_timestamp.strftime('%Y-%m-%d %H:%M'):<17} "
            f"{entry:>12} {stop:>12} {target:>12}  {note}"
        )

    stored = sum(1 for outcome in outcomes if outcome.created)
    print()
    print(
        f"{len(outcomes)} symbol(s) scanned, {stored} new signal(s) stored. "
        f"Score is 0-100 against the configured rule set - it is not a probability."
    )
    print("Use 'python main.py signal SYMBOL' for the full explanation of any row above.")
    return EXIT_OK


def _sync_before_scan(
    config: Config,
    symbols: Sequence[str],
    settings: StrategySettings,
    repos: Repositories,
) -> None:
    """Refresh stored candles from MT5 before scanning (``scan --sync``)."""
    connection = MT5Connection(config)
    try:
        connection.initialize()
        market = MarketDataService(connection, config)
        service = HistoryService(config, SymbolService(connection), market, repos)
        print("Refreshing stored candles from MT5 before the scan...")
        results = service.sync_all(
            symbols=list(symbols),
            timeframes=[settings.signal_timeframe, *settings.context_timeframes],
        )
        failed = [result for result in results if not result.ok]
        print(f"Refresh complete: {len(results) - len(failed)}/{len(results)} job(s) ok.")
        for result in failed:
            print(f"  {result.symbol} {result.timeframe}: {result.error}")
        print()
    finally:
        connection.shutdown()


def command_watch(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    """Analyse newly closed candles, once per candle per symbol.

    The anti-spam mechanism is the candle timestamp, not the wall clock: a symbol
    is only re-analysed when its newest *closed* candle has changed. That is what
    makes 'python main.py watch' safe to leave running - re-running a decision for
    a candle it has already decided would be both noise and a duplicate signal.
    """
    settings = config.signal
    symbols = parse_symbols(args.symbols, key="--symbols") if args.symbols else config.symbols
    service = SignalService(config, settings, repos)

    interval = max(2, int(args.interval))
    print_header(f"{config.app_name} watch - {settings.signal_timeframe} candle closes")
    print(f"Symbols:  {', '.join(symbols)}")
    print(f"Polling:  every {interval}s; a signal is produced only when a new candle has closed.")
    if args.sync:
        print("Refreshing stored candles from MT5 on every pass.")
    else:
        print("Reading stored candles only. Without --sync, a bar that was fetched while still")
        print("forming is refused until a later sync-history run refreshes it.")
    print("Stop with Ctrl+C.")
    print()

    decided: dict[str, Any] = {}
    # Seed from the journal first. A watch loop that is restarted - after a crash,
    # a reboot, or simply a second invocation - must not re-announce a candle that
    # has already produced a signal (requirements 37 and 38).
    for symbol in symbols:
        stored = repos.signals.latest_candle_timestamp(
            symbol, settings.signal_timeframe, settings.strategy_name
        )
        if stored is not None:
            decided[symbol] = stored
    iterations = 0
    max_iterations = 1 if args.once else (args.iterations if args.iterations else None)

    while True:
        iterations += 1
        now = utc_now()
        new_candles = 0

        if args.sync:
            # A freshly closed bar cannot be used until a sync has fetched the
            # finished version of it, so refresh before every pass.
            try:
                _sync_before_scan(config, symbols, settings, repos)
            except QuantDeckError as exc:
                # A transient MT5 problem must not kill a monitoring loop. Report
                # it, fall back to stored data, and try again on the next pass.
                print(f"[{format_utc(now)}] candle refresh failed: {exc}")
                print("Continuing with the stored candles already available.")
                print()

        for symbol in symbols:
            rows = repos.candles.latest_candles(symbol, settings.signal_timeframe, limit=2)
            if not rows:
                continue
            frame = frame_from_candle_rows(rows)
            closed = closed_candles(frame, settings.signal_timeframe, now)
            if closed.empty:
                continue
            latest = closed["timestamp"].iloc[-1].to_pydatetime()
            if decided.get(symbol) == latest:
                continue

            decided[symbol] = latest
            new_candles += 1
            print(f"[{format_utc(now)}] {symbol} {settings.signal_timeframe} "
                  f"candle {format_utc(latest)} closed")
            outcome = service.analyse(symbol, now=now, persist=not args.no_store)
            render_signal(outcome, settings)
            print()

        if new_candles == 0:
            print(f"[{format_utc(now)}] no new closed candles for {', '.join(symbols)}")

        if max_iterations is not None and iterations >= max_iterations:
            break
        time.sleep(interval)

    print()
    print(f"Watch finished after {iterations} pass(es).")
    return EXIT_OK


def command_signals(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    symbol = args.symbol.strip().upper() if args.symbol else None
    rows = repos.signals.recent(limit=max(1, args.limit), symbol=symbol, signal_type=args.type)

    print_header("Signal journal" + (f" - {symbol}" if symbol else "") + f" ({len(rows)} row(s))")
    if not rows:
        print("No stored signals.")
        print("Generate one with 'python main.py signal EURUSD M15'.")
        return EXIT_OK

    print(
        f"{'TIME (UTC)':<17} {'SYMBOL':<10} {'DIR':<5} {'SCORE':>5} "
        f"{'ENTRY':>12} {'STOP':>12} {'TARGET':>12}  {'STRATEGY':<18} STATUS"
    )
    for row in rows:
        direction = "BUY" if row["signal_type"] == SIGNAL_BUY else (
            "SELL" if row["signal_type"] == SIGNAL_SELL else "WAIT"
        )

        def price(value: Any) -> str:
            return "-" if value is None else f"{float(value):.5f}"

        print(
            f"{row['candle_timestamp']:<17} {row['symbol']:<10} {direction:<5} "
            f"{int(row['signal_score']):>5} "
            f"{price(row['reference_entry_price']):>12} {price(row['stop_loss']):>12} "
            f"{price(row['take_profit']):>12}  "
            f"{row['strategy_name'] + ' ' + row['strategy_version']:<18} {row['status']}"
        )

    print()
    print(f"Total stored: {repos.signals.count()}")
    print("Show the snapshot behind a row with 'python main.py signal SYMBOL' on the same candle.")
    return EXIT_OK


# ===========================================================================
# Backtest commands (Phase 3)
# ===========================================================================
def parse_date_arg(raw: str) -> datetime:
    """Parse a date string into an aware-UTC datetime."""
    clean = raw.strip()
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
    ):
        try:
            dt = datetime.strptime(clean, fmt)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ConfigError(f"Cannot parse date {raw!r}. Use YYYY-MM-DD or YYYY-MM-DD HH:MM.")


def build_backtest_settings(args: Any, config: Config) -> BacktestSettings:
    """Build BacktestSettings merging command-line options and defaults."""
    init_bal = (
        args.initial_balance
        if getattr(args, "initial_balance", None) is not None
        else DEFAULT_INITIAL_BALANCE
    )
    lots = (
        args.lots
        if getattr(args, "lots", None) is not None
        else DEFAULT_LOT_SIZE
    )
    slippage = (
        args.slippage
        if getattr(args, "slippage", None) is not None
        else DEFAULT_SLIPPAGE_POINTS
    )
    comm = (
        args.commission
        if getattr(args, "commission", None) is not None
        else DEFAULT_COMMISSION_PER_LOT
    )
    swap = (
        args.swap
        if getattr(args, "swap", None) is not None
        else DEFAULT_SWAP_PER_LOT_PER_NIGHT
    )
    spread_m = (
        args.spread_model
        if getattr(args, "spread_model", None) is not None
        else DEFAULT_SPREAD_MODEL
    )

    return BacktestSettings(
        initial_balance=float(init_bal),
        lot_size=float(lots),
        commission_per_lot=float(comm),
        slippage_points=float(slippage),
        spread_model=str(spread_m),
        swap_per_lot_per_night=float(swap),
    )


def command_backtest(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    timeframe_or_code = _valid_timeframe_or_error(args.timeframe)
    if isinstance(timeframe_or_code, int):
        return timeframe_or_code
    timeframe = timeframe_or_code

    start = parse_date_arg(args.start)
    end = parse_date_arg(args.end)
    bt_settings = build_backtest_settings(args, config)
    strat_settings = config.signal

    service = BacktestService(config, strat_settings, repos)
    result = service.run_backtest(
        args.symbol,
        timeframe,
        start,
        end,
        settings=bt_settings,
        persist=True,
    )

    if getattr(args, "json", False):
        import json
        payload = {
            "run_uuid": result.run_uuid,
            "symbol": result.symbol,
            "timeframe": result.timeframe,
            "status": result.status,
            "metrics": asdict(result.metrics),
            "statistics": asdict(result.statistics),
        }
        print(json.dumps(payload, indent=2, default=str))
    else:
        groups = build_breakdowns(result.trades)
        print(render_summary(result, groups=groups))

    if args.save_report or args.report_file:
        path = Path(args.report_file or f"backtest_{result.symbol}_{result.run_uuid[:8]}.txt")
        groups = build_breakdowns(result.trades)
        text = render_report_file(result, groups=groups)
        path.write_text(text, encoding="utf-8")
        print(f"\nReport written to: {path.resolve()}")

    return EXIT_OK if result.status == "COMPLETED" else EXIT_ERROR


def command_backtest_all(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    symbols = parse_symbols(args.symbols) if getattr(args, "symbols", None) else config.symbols
    if not symbols:
        raise ConfigError("No symbols configured for backtest-all.")

    timeframe_or_code = _valid_timeframe_or_error(args.timeframe)
    if isinstance(timeframe_or_code, int):
        return timeframe_or_code
    timeframe = timeframe_or_code

    start = parse_date_arg(args.start)
    end = parse_date_arg(args.end)
    bt_settings = build_backtest_settings(args, config)
    strat_settings = config.signal

    service = BacktestService(config, strat_settings, repos)

    results: list[BacktestRunResult] = []
    print("=" * 74)
    print(f"TRADELAB MULTI-SYMBOL BACKTEST: {', '.join(symbols)}")
    print(f"Period: {start:%Y-%m-%d} -> {end:%Y-%m-%d} UTC | Timeframe: {timeframe}")
    print("=" * 74)

    for sym in symbols:
        print(f"\n>>> Running backtest for {sym}...")
        res = service.run_backtest(sym, timeframe, start, end, settings=bt_settings, persist=True)
        results.append(res)
        groups = build_breakdowns(res.trades)
        print(render_summary(res, groups=groups))
        if getattr(args, "save_report", False):
            path = Path(f"backtest_{sym}_{res.run_uuid[:8]}.txt")
            path.write_text(render_report_file(res, groups=groups), encoding="utf-8")
            print(f"Report saved to {path.name}")

    print("\n" + "=" * 74)
    print("MULTI-SYMBOL PERFORMANCE SUMMARY")
    print("=" * 74)
    print(f"{'SYMBOL':<10}{'TRADES':>8}{'WIN RATE':>12}{'NET PNL':>14}{'PF':>10}{'MAX DD':>12}{'STATUS':>12}")
    print("-" * 74)
    for r in results:
        wr_str = f"{r.metrics.win_rate * 100:.1f}%" if r.metrics.win_rate is not None else "-"
        pnl_str = f"{r.metrics.net_profit:+.2f}"
        pf_str = f"{r.metrics.profit_factor:.2f}" if r.metrics.profit_factor is not None else "-"
        dd_str = f"-{r.metrics.maximum_drawdown:.2f}"
        print(f"{r.symbol:<10}{r.metrics.total_trades:>8}{wr_str:>12}{pnl_str:>14}{pf_str:>10}{dd_str:>12}{r.status:>12}")
    print("=" * 74)
    return EXIT_OK


def command_backtests(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    runs = repos.backtests.recent_runs(limit=args.limit, symbol=args.symbol)
    if not runs:
        print("No backtest runs found.")
        return EXIT_OK

    print(
        f"{'UUID':<10}{'SYMBOL':<8}{'TF':<5}{'START -> END':<25}"
        f"{'TRADES':>7}{'WIN%':>7}{'NET PNL':>10}{'PF':>7}{'STATUS':<10}"
    )
    print("-" * 92)
    for row in runs:
        uuid_short = str(row["uuid"])[:8]
        period = f"{str(row['start_date'])[:10]} -> {str(row['end_date'])[:10]}"
        wr_val = row["win_rate"]
        wr_str = f"{float(wr_val)*100:.1f}%" if wr_val is not None else "-"
        pnl_val = row["net_profit"]
        pnl_str = f"{float(pnl_val):+.2f}" if pnl_val is not None else "-"
        pf_val = row["profit_factor"]
        pf_str = f"{float(pf_val):.2f}" if pf_val is not None else "-"
        print(
            f"{uuid_short:<10}{row['symbol']:<8}{row['timeframe']:<5}{period:<25}"
            f"{int(row['trades_closed']):>7}{wr_str:>7}{pnl_str:>10}{pf_str:>7}{row['status']:<10}"
        )
    print(f"\nTotal runs: {repos.backtests.count(args.symbol)}")
    print("View a report with: python main.py backtest-report <UUID>")
    return EXIT_OK


def command_backtest_report(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    service = BacktestService(config, config.signal, repos)
    uuid_arg = args.uuid.strip()
    row = repos.backtests.find_run(uuid_arg)
    if row is None:
        recent = repos.backtests.recent_runs(limit=100)
        matches = [r for r in recent if str(r["uuid"]).startswith(uuid_arg)]
        if len(matches) == 1:
            row = matches[0]
            uuid_arg = str(row["uuid"])
        elif len(matches) > 1:
            print(f"Multiple runs match prefix {uuid_arg!r}. Please specify more characters.")
            return EXIT_ERROR

    if row is None:
        print(f"Backtest run {uuid_arg!r} not found in database.")
        return EXIT_ERROR

    result = service.get_run_result(uuid_arg)
    if result is None:
        print(f"Could not load run data for {uuid_arg}.")
        return EXIT_ERROR

    groups = build_breakdowns(result.trades)
    report_text = render_report_file(result, groups=groups)
    print(report_text)

    if args.report_file:
        out_path = Path(args.report_file)
        out_path.write_text(report_text, encoding="utf-8")
        print(f"Report written to: {out_path.resolve()}")

    return EXIT_OK


def command_backtest_trades(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    service = BacktestService(config, config.signal, repos)
    uuid_arg = args.uuid.strip()
    row = repos.backtests.find_run(uuid_arg)
    if row is None:
        recent = repos.backtests.recent_runs(limit=100)
        matches = [r for r in recent if str(r["uuid"]).startswith(uuid_arg)]
        if len(matches) == 1:
            row = matches[0]
            uuid_arg = str(row["uuid"])
        elif len(matches) > 1:
            print(f"Multiple runs match prefix {uuid_arg!r}. Please specify more characters.")
            return EXIT_ERROR

    if row is None:
        print(f"Backtest run {uuid_arg!r} not found in database.")
        return EXIT_ERROR

    result = service.get_run_result(uuid_arg)
    if result is None:
        print(f"Could not load run data for {uuid_arg}.")
        return EXIT_ERROR

    print(render_trades(result, limit=args.limit))
    return EXIT_OK


# ===========================================================================
# Phase 4 - Adaptive learning commands
# ===========================================================================
def command_learning_status(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    service = LearningService(repos, config.learning)
    summary = service.get_status_summary()
    if getattr(args, "json", False):
        import json
        print(json.dumps(summary, indent=2))
        return EXIT_OK

    print("=" * 74)
    print("TRADELAB PHASE 4 - ADAPTIVE LEARNING STATUS")
    print("=" * 74)
    print(f"Signal features recorded : {summary['features_recorded']}")
    print(f"Total outcomes tracked   : {summary['outcomes_total']}")
    print(f"  - Completed outcomes   : {summary['outcomes_completed']}")
    print(f"  - Pending/Open outcomes: {summary['outcomes_pending']}")
    print(f"Total models created     : {summary['models_total']}")
    print("-" * 74)

    active = summary["active_model"]
    if active:
        print(f"Active Model UUID        : {active['uuid']}")
        print(f"Model Version            : {active['version']}")
        print(f"Promoted At              : {active['promoted_at']}")
        print(f"Training Samples         : {active['training_samples']}")
        print(f"Validation Samples       : {active['validation_samples']}")
    else:
        print("Active Model             : NONE (baseline mode active)")

    print("-" * 74)
    base = summary["historical_baseline"]
    wr_str = f"{base['win_rate'] * 100:.1f}%" if base['win_rate'] is not None else "-"
    ci_str = f"[{base['ci_lower']*100:.1f}%, {base['ci_upper']*100:.1f}%]" if base['ci_lower'] is not None else "-"
    exp_str = f"{base['expectancy_r']:+.2f}R" if base['expectancy_r'] is not None else "-"
    print(f"Historical Sample Size   : {base['sample_size']} ({base['evidence_status']})")
    print(f"Baseline Win Rate        : {wr_str} (95% Wilson CI: {ci_str})")
    print(f"Baseline Expectancy      : {exp_str}")

    print("-" * 74)
    drift = summary["latest_drift"]
    if drift:
        print(f"Drift Status             : {drift['status']}")
        print(f"Drift Summary            : {drift['summary']}")
        print(f"Last Evaluated           : {drift['created_at']}")
    else:
        print("Drift Status             : NO ASSESSMENTS RECORDED")
    print("=" * 74)
    return EXIT_OK


def command_learning_update(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    service = LearningService(repos, config.learning)
    limit = getattr(args, "limit", None)
    print("Updating pending signal outcomes using historical market candles...")
    counts = service.update_outcomes(limit=limit)
    print("=" * 74)
    print("OUTCOME UPDATE RESULTS")
    print("=" * 74)
    print(f"Signals evaluated : {counts['evaluated']}")
    print(f"  - Wins          : {counts['wins']}")
    print(f"  - Losses        : {counts['losses']}")
    print(f"  - Expired       : {counts['expired']}")
    print(f"  - Still open    : {counts['still_open']}")
    if counts["invalid"] > 0:
        print(f"  - Invalid data  : {counts['invalid']}")
    print("=" * 74)
    return EXIT_OK


def command_learning_report(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    service = LearningService(repos, config.learning)
    global_stats = service.get_historical_stats()

    print("=" * 74)
    print("TRADELAB PHASE 4 - LEARNING & RELIABILITY REPORT")
    print("=" * 74)
    wr_str = f"{global_stats.win_rate * 100:.1f}%" if global_stats.win_rate is not None else "-"
    ci_str = f"[{global_stats.ci_lower*100:.1f}%, {global_stats.ci_upper*100:.1f}%]" if global_stats.ci_lower is not None else "-"
    exp_str = f"{global_stats.expectancy:+.2f}R" if global_stats.expectancy is not None else "-"
    pf_str = f"{global_stats.profit_factor:.2f}" if global_stats.profit_factor is not None else "-"

    print(f"Global Completed Observations : {global_stats.sample_size}")
    print(f"Evidence Status               : {global_stats.evidence_status.value}")
    print(f"Wins / Losses / Break-evens   : {global_stats.wins} / {global_stats.losses} / {global_stats.break_evens}")
    print(f"Observed Win Rate             : {wr_str} (95% Wilson CI: {ci_str})")
    print(f"Average Realised R            : {global_stats.average_r:+.2f}R" if global_stats.average_r is not None else "Average Realised R: -")
    print(f"Expectancy                    : {exp_str}")
    print(f"Profit Factor                 : {pf_str}")
    print(f"Longest Losing Streak         : {global_stats.longest_losing_streak}")
    print("-" * 74)

    # Breakdowns by symbol
    print(f"{'SYMBOL':<10}{'OBS':>6}{'WINS':>6}{'LOSSES':>8}{'WIN%':>8}{'EXPECTANCY':>12}  {'STATUS':<22}")
    print("-" * 74)
    symbols = config.symbols
    for sym in symbols:
        st = service.get_historical_stats(symbol=sym)
        sym_wr = f"{st.win_rate * 100:.1f}%" if st.win_rate is not None else "-"
        sym_exp = f"{st.expectancy:+.2f}R" if st.expectancy is not None else "-"
        print(f"{sym:<10}{st.sample_size:>6}{st.wins:>6}{st.losses:>8}{sym_wr:>8}{sym_exp:>12}  {st.evidence_status.value:<22}")
    print("=" * 74)
    print("Note: Historical success rates do not guarantee future performance.")
    return EXIT_OK


def command_learning_train(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    service = LearningService(repos, config.learning)
    print("Training candidate statistical calibrator on finalized historical outcomes...")
    try:
        model = service.train_candidate()
    except ValueError as exc:
        print(f"Training blocked: {exc}")
        return EXIT_ERROR

    print("=" * 74)
    print("CANDIDATE MODEL CREATED")
    print("=" * 74)
    print(f"Model UUID         : {model.model_uuid}")
    print(f"Version            : {model.model_version}")
    print(f"Status             : {model.status.value}")
    print(f"Training Window    : {model.training_start:%Y-%m-%d} -> {model.training_end:%Y-%m-%d}")
    print(f"Training Samples   : {model.training_samples}")
    print(f"In-sample Brier    : {model.metrics.get('brier_score', 0):.4f}")
    print(f"Baseline Brier     : {model.metrics.get('baseline_brier', 0):.4f}")
    print(f"In-sample Log Loss : {model.metrics.get('log_loss', 0):.4f}")
    print(f"Artifact Saved To  : {model.artifact_path}")
    print("-" * 74)
    print("Next step: Run validation before promotion:")
    print(f"  python main.py learning-validate {model.model_uuid}")
    print("=" * 74)
    return EXIT_OK


def command_learning_validate(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    service = LearningService(repos, config.learning)
    model_uuid = getattr(args, "model_uuid", None)
    if not model_uuid:
        models = repos.learning.list_models()
        candidates = [m for m in models if m.status == ModelStatus.CANDIDATE]
        if not candidates:
            print("No candidate models available for validation. Run 'python main.py learning-train' first.")
            return EXIT_ERROR
        model_uuid = candidates[0].model_uuid
    else:
        model_uuid = model_uuid.strip()
        models = repos.learning.list_models()
        matches = [m for m in models if m.model_uuid.startswith(model_uuid)]
        if len(matches) == 1:
            model_uuid = matches[0].model_uuid
        elif len(matches) > 1:
            print(f"Multiple models match prefix {model_uuid!r}. Specify more characters.")
            return EXIT_ERROR

    print(f"Running chronological walk-forward validation for model {model_uuid}...")
    try:
        passed, folds, updated_model = service.validate_candidate(model_uuid)
    except ValueError as exc:
        print(f"Validation error: {exc}")
        return EXIT_ERROR

    print("=" * 74)
    print(f"WALK-FORWARD VALIDATION RESULTS — {'PASSED' if passed else 'FAILED'}")
    print("=" * 74)
    print(f"Model UUID       : {updated_model.model_uuid}")
    print(f"New Status       : {updated_model.status.value}")
    print(f"Evaluation Folds : {len(folds)}")
    print("-" * 74)
    print(f"{'FOLD':<6}{'VAL DATES':<23}{'VAL N':>7}{'CAND BRIER':>12}{'BASE BRIER':>12}{'LOG LOSS':>10}{'PASS':>6}")
    print("-" * 74)
    for f in folds:
        d_str = f"{f.val_start:%Y-%m-%d} -> {f.val_end:%m-%d}"
        p_str = "YES" if f.passed else "NO"
        print(f"{f.fold_index:<6}{d_str:<23}{f.val_samples:>7}{f.brier_score:>12.4f}{f.baseline_brier_score:>12.4f}{f.log_loss:>10.4f}{p_str:>6}")
    print("-" * 74)
    m = updated_model.metrics
    cand_b = m.get('val_candidate_brier', 0.0)
    base_b = m.get('val_baseline_brier', 0.0)
    print(f"Mean Candidate Brier Score : {cand_b:.4f}")
    print(f"Mean Baseline Brier Score  : {base_b:.4f}")
    if passed:
        print("\nCandidate successfully passed chronological validation against baseline.")
        print("To promote this model to ACTIVE:")
        print(f"  python main.py learning-promote {updated_model.model_uuid}")
    else:
        print(f"\nCandidate rejected: {updated_model.rejection_reason}")
    print("=" * 74)
    return EXIT_OK if passed else EXIT_ERROR


def command_learning_models(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    models = repos.learning.list_models()
    if not models:
        print("No models recorded in the database. Run 'python main.py learning-train' to train one.")
        return EXIT_OK

    print("=" * 74)
    print("TRADELAB STATISTICAL LEARNING MODELS")
    print("=" * 74)
    print(f"{'UUID':<10}{'VER':<7}{'STATUS':<12}{'TRAIN N':>8}{'VAL N':>8}{'CREATED':<18}{'PROMOTED':<18}")
    print("-" * 74)
    for m in models:
        uuid_short = m.model_uuid[:8]
        created = m.created_at.strftime("%Y-%m-%d %H:%M")
        promoted = m.promoted_at.strftime("%Y-%m-%d %H:%M") if m.promoted_at else "-"
        print(f"{uuid_short:<10}{m.model_version:<7}{m.status.value:<12}{m.training_samples:>8}{m.validation_samples:>8}{created:<18}{promoted:<18}")
    print("=" * 74)
    return EXIT_OK


def command_learning_promote(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    service = LearningService(repos, config.learning)
    model_uuid = args.model_uuid.strip()

    all_models = repos.learning.list_models()
    matches = [m for m in all_models if m.model_uuid.startswith(model_uuid)]
    if len(matches) == 1:
        model_uuid = matches[0].model_uuid
    elif len(matches) > 1:
        print(f"Multiple models match prefix {model_uuid!r}. Specify more characters.")
        return EXIT_ERROR

    try:
        promoted = service.promote_candidate(model_uuid)
    except ValueError as exc:
        print(f"Promotion failed: {exc}")
        return EXIT_ERROR

    print("=" * 74)
    print("MODEL PROMOTION SUCCESSFUL")
    print("=" * 74)
    print(f"Model UUID : {promoted.model_uuid}")
    print(f"Version    : {promoted.model_version}")
    print(f"Status     : {promoted.status.value}")
    print(f"Promoted At: {promoted.promoted_at}")
    print("This model is now ACTIVE and will evaluate new incoming Phase 2 signals.")
    print("=" * 74)
    return EXIT_OK


def command_learning_rollback(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    service = LearningService(repos, config.learning)
    model_uuid = args.model_uuid.strip()
    reason = getattr(args, "reason", "Operator rollback")

    all_models = repos.learning.list_models()
    matches = [m for m in all_models if m.model_uuid.startswith(model_uuid)]
    if len(matches) == 1:
        model_uuid = matches[0].model_uuid
    elif len(matches) > 1:
        print(f"Multiple models match prefix {model_uuid!r}. Specify more characters.")
        return EXIT_ERROR

    try:
        restored = service.rollback_model(model_uuid, reason=reason)
    except ValueError as exc:
        print(f"Rollback failed: {exc}")
        return EXIT_ERROR

    print("=" * 74)
    print("MODEL ROLLBACK SUCCESSFUL")
    print("=" * 74)
    print(f"Active Model Restored : {restored.model_uuid}")
    print(f"Version               : {restored.model_version}")
    print(f"Status                : {restored.status.value}")
    print(f"Reason                : {reason}")
    print("=" * 74)
    return EXIT_OK


def command_learning_drift(args: Any, config: Config, db: Database, repos: Repositories) -> int:
    service = LearningService(repos, config.learning)
    print("Evaluating concept and performance drift over recent signals...")
    report = service.run_drift_monitoring()

    print("=" * 74)
    print(f"DRIFT MONITORING REPORT — {report.status.value}")
    print("=" * 74)
    print(f"Recent Evaluation Window  : {report.window_samples} observations")
    print(f"Reference Baseline Window : {report.reference_samples} observations")
    rec_wr = f"{report.recent_win_rate*100:.1f}%" if report.recent_win_rate is not None else "-"
    ref_wr = f"{report.reference_win_rate*100:.1f}%" if report.reference_win_rate is not None else "-"
    delta_wr = f"{report.win_rate_delta*100:+.1f}%" if report.win_rate_delta is not None else "-"
    print(f"Recent Win Rate           : {rec_wr} vs Ref: {ref_wr} (Delta: {delta_wr})")
    rec_exp = f"{report.recent_expectancy:+.2f}R" if report.recent_expectancy is not None else "-"
    ref_exp = f"{report.reference_expectancy:+.2f}R" if report.reference_expectancy is not None else "-"
    delta_exp = f"{report.expectancy_delta:+.2f}R" if report.expectancy_delta is not None else "-"
    print(f"Recent Expectancy         : {rec_exp} vs Ref: {ref_exp} (Delta: {delta_exp})")
    print("-" * 74)
    print(f"Summary: {report.summary}")
    print("=" * 74)
    return EXIT_OK


# ===========================================================================
# Phase 5 - Production readiness, monitoring & decision support commands
# ===========================================================================
def command_preflight(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    service = PreflightService(config, db, repos)
    report = service.run_preflight()

    if getattr(args, "json", False):
        import json
        payload = {
            "timestamp": report.timestamp.isoformat(),
            "app_name": report.app_name,
            "version": report.version,
            "is_ready": report.is_ready,
            "checks": [
                {
                    "name": c.name,
                    "category": c.category,
                    "status": c.status,
                    "message": c.message,
                    "details": c.details,
                }
                for c in report.checks
            ],
        }
        print(json.dumps(payload, indent=2))
        return EXIT_OK if report.is_ready else EXIT_ERROR

    print_header(f"{report.app_name} System Preflight Audit - v{report.version}")
    print(f"Timestamp: {format_utc(report.timestamp, suffix=True)}")
    print()
    print(f"{'CHECK':<25} {'CATEGORY':<14} {'STATUS':<8} DETAILS")
    print("-" * 74)
    for c in report.checks:
        status_tag = f"[{c.status}]"
        print(f"{c.name:<25} {c.category:<14} {status_tag:<8} {c.message}")
        if c.details:
            print(f"{'':<25} {'':<14} {'':<8} {c.details}")
    print("-" * 74)
    if report.is_ready:
        print("\nPREFLIGHT VERDICT: [PASS] System is READY for live signal monitoring.")
        return EXIT_OK
    else:
        print("\nPREFLIGHT VERDICT: [FAIL] Issues detected that require attention.")
        return EXIT_ERROR


def command_status(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    now = utc_now()
    lock_file = config.database_path.parent / "quantdeck.lock"
    lock_active = lock_file.exists()
    lock_pid = None
    if lock_active:
        try:
            lock_pid = int(lock_file.read_text(encoding="utf-8").strip())
        except Exception:
            pass

    # Check MT5
    connection = MT5Connection(config)
    mt5_ok = False
    terminal_info = None
    account_info = None
    mt5_err = None
    try:
        connection.initialize()
        terminal_info = connection.terminal_info()
        account_info = connection.account_info()
        mt5_ok = True
    except Exception as exc:
        mt5_err = str(exc)
    finally:
        try:
            connection.shutdown()
        except Exception:
            pass

    # Database & candles
    db_size = db.file_size_bytes()
    db_integrity = db.integrity_check()
    schema_ver = get_schema_version(db)
    candle_count = repos.candles.count()
    latest_candle = repos.candles.latest_overall()

    # Signals
    total_signals = repos.signals.count()
    type_counts = {r["signal_type"]: r["signals"] for r in repos.signals.type_counts()}
    buy_signals = type_counts.get(SIGNAL_BUY, 0)
    sell_signals = type_counts.get(SIGNAL_SELL, 0)
    wait_signals = type_counts.get(SIGNAL_WAIT, 0)

    # Outcomes
    total_outcomes = repos.learning.count_outcomes()
    pending_signals = len(repos.learning.get_signals_pending_evaluation())
    active_model = repos.learning.get_active_model()

    if getattr(args, "json", False):
        import json
        payload = {
            "timestamp": now.isoformat(),
            "version": __version__,
            "phase": __phase__,
            "lock": {"active": lock_active, "pid": lock_pid},
            "mt5": {
                "ok": mt5_ok,
                "error": mt5_err,
                "terminal": terminal_info.name if terminal_info else None,
                "broker": terminal_info.company if terminal_info else None,
                "account": account_info.login if account_info else None,
                "currency": account_info.currency if account_info else None,
            },
            "database": {
                "path": str(config.database_path),
                "size_bytes": db_size,
                "schema_version": schema_ver,
                "integrity": db_integrity,
                "candle_count": candle_count,
            },
            "signals": {
                "total": total_signals,
                "buy": buy_signals,
                "sell": sell_signals,
                "wait": wait_signals,
            },
            "learning": {
                "active_model": active_model.model_version if active_model else "BASELINE_ONLY",
                "evaluated_outcomes": total_outcomes,
                "pending_signals": pending_signals,
            },
        }
        print(json.dumps(payload, indent=2))
        return EXIT_OK

    print_header(f"{config.app_name} System Status - Phase {__phase__} (v{__version__})")
    print(f"Status As Of (UTC)     : {format_utc(now, suffix=True)}")
    print(f"Process Monitor Lock   : {'ACTIVE (PID ' + str(lock_pid) + ')' if lock_active else 'IDLE (No active monitor)'}")
    print()

    print("MetaTrader 5 Terminal:")
    if mt5_ok and terminal_info:
        acc_str = f"{account_info.login} ({account_info.currency or 'USD'}, 1:{account_info.leverage})" if account_info else "-"
        print("  Connection           : OK")
        print(f"  Terminal / Broker    : {terminal_info.name} (build {terminal_info.build}) via {terminal_info.company}")
        print(f"  Account              : {acc_str}")
    else:
        print(f"  Connection           : OFFLINE ({mt5_err or 'terminal unavailable'})")
    print()

    print("Local Storage (SQLite):")
    print(f"  Database Path        : {config.database_path}")
    print(f"  Database Size        : {f'{db_size:,} bytes' if db_size is not None else '-'}")
    print(f"  Schema Version       : {schema_ver} (expected {SCHEMA_VERSION})")
    print(f"  Integrity Check      : {db_integrity}")
    print(f"  Historical Candles   : {candle_count:,} stored")
    if latest_candle:
        print(f"  Latest Candle Stored : {latest_candle['symbol']} {latest_candle['timeframe']} at {latest_candle['timestamp']} UTC")
    print()

    print("Signal Engine & Journal:")
    print(f"  Active Strategy      : {config.signal.strategy_name} ({config.signal.strategy_version})")
    print(f"  Timeframe Mode       : Entry {config.signal.signal_timeframe} | Context {', '.join(config.signal.context_timeframes)}")
    print(f"  Total Signals Stored : {total_signals:,} (BUY: {buy_signals:,} | SELL: {sell_signals:,} | WAIT: {wait_signals:,})")
    print()

    print("Adaptive Learning & Governance:")
    if active_model is not None:
        print(f"  Active Model         : {active_model.model_version} ({active_model.model_uuid[:8]}) - ACTIVE")
        print(f"  Model Type           : {active_model.model_type}")
    else:
        print("  Active Model         : NONE (Baseline Strategy active - Phase 2 deterministic rules)")
    print(f"  Evaluated Outcomes   : {total_outcomes:,} signals tracked")
    print(f"  Pending Evaluation   : {pending_signals:,} signals awaiting subsequent candle closes")
    print()

    ready = (db_integrity == "ok") and (schema_ver == SCHEMA_VERSION)
    print(f"OPERATIONAL VERDICT: [{'READY' if ready else 'DEGRADED'}] System configured for manual signal monitoring.")
    return EXIT_OK if ready else EXIT_ERROR


def command_monitor(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    symbols = parse_symbols(args.symbols, key="--symbols") if getattr(args, "symbols", None) else config.symbols
    interval = getattr(args, "interval", 10)
    once = getattr(args, "once", False)
    iterations = 1 if once else getattr(args, "iterations", 0)
    max_iter = iterations if iterations > 0 else None
    enable_sound = not getattr(args, "no_alert", False)
    sync_mt5 = not getattr(args, "no_sync", False)

    print_header(f"{config.app_name} Live Signal Monitoring - Phase 5")
    print(f"Monitored Symbols : {', '.join(symbols)}")
    print(f"Signal Timeframe  : {config.signal.signal_timeframe}")
    print(f"Polling Interval  : {interval}s")
    print(f"MT5 Incremental Sync: {'Enabled' if sync_mt5 else 'Disabled (Offline/Local DB)'}")
    print(f"Sound Alerts      : {'Enabled' if enable_sound else 'Disabled'}")
    print("Press Ctrl+C to stop monitoring gracefully.\n")

    def _on_signal(outcome: SignalOutcome) -> None:
        if outcome.decision:
            d = outcome.decision
            print(f"[{format_utc(utc_now())}] {d.symbol} {d.timeframe} -> {d.signal_type} (Score: {d.score}/100)")

    service = MonitoringService(
        config=config,
        db=db,
        repos=repos,
        poll_interval_sec=float(interval),
        enable_sound=enable_sound,
        on_signal_callback=_on_signal,
    )

    try:
        stats = service.run(
            symbols=symbols,
            max_iterations=max_iter,
            sync_mt5=sync_mt5,
        )
        print_header("Monitoring Session Telemetry")
        print(f"Cycles Completed      : {stats.cycles_completed}")
        print(f"Closed Bars Detected  : {stats.closed_bars_detected}")
        print(f"Signals Generated     : {stats.signals_generated}")
        print(f"Actionable (BUY/SELL) : {stats.actionable_signals}")
        print(f"Outcomes Evaluated    : {stats.outcomes_evaluated}")
        if stats.last_error:
            print(f"Last Error Encountered: {stats.last_error}")
        return EXIT_OK
    except KeyboardInterrupt:
        print("\nMonitoring interrupted by operator.")
        return EXIT_OK
    except Exception as exc:
        logger.exception("Monitoring loop failed: %s", exc)
        print(f"\nMonitoring loop error: {exc}", file=sys.stderr)
        return EXIT_ERROR


def command_performance(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    symbol = args.symbol.strip().upper() if getattr(args, "symbol", None) else None
    timeframe = normalize_timeframe(args.timeframe) if getattr(args, "timeframe", None) else None

    query = """
    SELECT s.symbol, s.timeframe, s.signal_type, s.signal_score, s.strategy_name, s.strategy_version,
           o.status, o.net_pnl, o.r_multiple, o.exit_reason, o.bars_held, o.evaluated_at
      FROM learning_outcomes o
      JOIN signals s ON o.signal_uuid = s.uuid
     WHERE 1=1
    """
    params: list[Any] = []
    if symbol:
        query += " AND s.symbol = ?"
        params.append(symbol)
    if timeframe:
        query += " AND s.timeframe = ?"
        params.append(timeframe)
    query += " ORDER BY o.evaluated_at ASC"

    rows = db.query(query, tuple(params))
    total_evaluated = len(rows)

    wins = [r for r in rows if r["status"] == "WIN"]
    losses = [r for r in rows if r["status"] == "LOSS"]
    expired = [r for r in rows if r["status"] == "EXPIRED"]

    win_count = len(wins)
    loss_count = len(losses)
    expired_count = len(expired)
    effective_trades = win_count + loss_count
    win_rate = (win_count / effective_trades) if effective_trades > 0 else 0.0

    gross_profit_r = sum(float(r["r_multiple"] or 0.0) for r in wins)
    gross_loss_r = abs(sum(float(r["r_multiple"] or 0.0) for r in losses))
    net_r = gross_profit_r - gross_loss_r
    profit_factor = (gross_profit_r / gross_loss_r) if gross_loss_r > 1e-9 else (float("inf") if gross_profit_r > 0 else 0.0)
    expectancy = (net_r / total_evaluated) if total_evaluated > 0 else 0.0

    symbols_breakdown: dict[str, dict[str, Any]] = {}
    for r in rows:
        sym = r["symbol"]
        if sym not in symbols_breakdown:
            symbols_breakdown[sym] = {"total": 0, "wins": 0, "losses": 0, "expired": 0, "net_r": 0.0}
        sb = symbols_breakdown[sym]
        sb["total"] += 1
        if r["status"] == "WIN":
            sb["wins"] += 1
        elif r["status"] == "LOSS":
            sb["losses"] += 1
        elif r["status"] == "EXPIRED":
            sb["expired"] += 1
        sb["net_r"] += float(r["r_multiple"] or 0.0)

    if getattr(args, "json", False):
        import json
        payload = {
            "total_evaluated": total_evaluated,
            "wins": win_count,
            "losses": loss_count,
            "expired": expired_count,
            "win_rate": round(win_rate, 4),
            "profit_factor": round(profit_factor, 2) if profit_factor != float("inf") else "inf",
            "expectancy_r": round(expectancy, 4),
            "net_r": round(net_r, 2),
            "symbols": symbols_breakdown,
            "disclaimer": "Simulated signal outcomes based on Phase 3 execution rules - NOT live executed trading results.",
        }
        print(json.dumps(payload, indent=2))
        return EXIT_OK

    print_header(f"{config.app_name} Signal Outcome Performance")
    if symbol or timeframe:
        print(f"Filter: Symbol={symbol or 'ALL'}, Timeframe={timeframe or 'ALL'}")
    print()
    print(f"Total Evaluated Signals : {total_evaluated}")
    print(f"Outcome Breakdown       : {win_count} WIN | {loss_count} LOSS | {expired_count} EXPIRED")
    print(f"Win Rate (Wins / (W+L)) : {win_rate * 100:.1f}%")
    print(f"Gross Profit (R)        : +{gross_profit_r:.2f}R")
    print(f"Gross Loss (R)          : -{gross_loss_r:.2f}R")
    print(f"Net Realized R          : {net_r:+.2f}R")
    pf_str = f"{profit_factor:.2f}" if profit_factor != float("inf") else "inf"
    print(f"Profit Factor           : {pf_str}")
    print(f"Statistical Expectancy  : {expectancy:+.2f}R per signal")
    print()
    if symbols_breakdown:
        print(f"{'SYMBOL':<10} {'EVALUATED':>10} {'WINS':>6} {'LOSSES':>8} {'EXPIRED':>8} {'WIN RATE':>10} {'NET R':>10}")
        print("-" * 66)
        for sym, sb in sorted(symbols_breakdown.items()):
            w_l = sb["wins"] + sb["losses"]
            sym_wr = f"{(sb['wins'] / w_l * 100):.1f}%" if w_l > 0 else "-"
            print(f"{sym:<10} {sb['total']:>10} {sb['wins']:>6} {sb['losses']:>8} {sb['expired']:>8} {sym_wr:>10} {sb['net_r']:>+9.2f}R")
        print("-" * 66)
    else:
        print("No evaluated signal outcomes recorded yet.")
        print("Outcomes are resolved automatically when newer market candles close.")
    print()
    print("DISCLAIMER: Performance metrics are simulated outcomes calculated by replaying subsequent")
    print("market candles against Phase 3 simulated execution rules. They do NOT represent live")
    print("broker execution, live fill prices, or live account profits.")
    return EXIT_OK


def command_report(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    lines = []
    lines.append(f"# {config.app_name} Comprehensive Operational & Performance Report")
    lines.append(f"Generated At: {format_utc(utc_now(), suffix=True)} | Version: {__version__} (Phase {__phase__})\n")

    # Run preflight
    preflight = PreflightService(config, db, repos).run_preflight()
    lines.append("## 1. System Health & Safety Audit")
    lines.append(f"Preflight Readiness: {'[PASS] Ready' if preflight.is_ready else '[FAIL] Issues Detected'}\n")
    lines.append("| Check | Category | Status | Details |")
    lines.append("| :--- | :--- | :--- | :--- |")
    for c in preflight.checks:
        lines.append(f"| {c.name} | {c.category} | {c.status} | {c.message} |")
    lines.append("")

    # Signals
    total_signals = repos.signals.count()
    type_counts = {r["signal_type"]: r["signals"] for r in repos.signals.type_counts()}
    lines.append("## 2. Signal Journal Summary")
    lines.append(f"- **Total Signals Generated**: {total_signals:,}")
    lines.append(f"- **BUY Signals**: {type_counts.get(SIGNAL_BUY, 0):,}")
    lines.append(f"- **SELL Signals**: {type_counts.get(SIGNAL_SELL, 0):,}")
    lines.append(f"- **WAIT Observations**: {type_counts.get(SIGNAL_WAIT, 0):,}\n")

    # Learning & Outcomes
    total_outcomes = repos.learning.count_outcomes()
    pending = len(repos.learning.get_signals_pending_evaluation())
    active_model = repos.learning.get_active_model()
    lines.append("## 3. Learning & Model Governance")
    lines.append(f"- **Active Model**: {active_model.model_version if active_model else 'None (Baseline Strategy Enforced)'}")
    lines.append(f"- **Tracked Outcomes**: {total_outcomes:,} evaluated")
    lines.append(f"- **Pending Evaluation**: {pending:,} signals awaiting resolution\n")

    # Safety confirmation
    lines.append("## 4. Safety Audit & Non-Execution Enforcement")
    lines.append("- **Live Order Execution**: ABSENT AND FORBIDDEN BY DESIGN.")
    lines.append("- **Verification**: Automated audit confirms zero MT5 live order-execution APIs exist.")
    lines.append("- **Operating Mode**: Informational decision-support only. The trader must manually evaluate and execute any order in MetaTrader 5.\n")

    lines.append("## 5. Risk & Forward Performance Notice")
    lines.append("> [!NOTE]")
    lines.append("> All win rates, profit factors, and expectancy figures are calculated from deterministic")
    lines.append("> historical simulation and simulated signal outcome tracking. They are not guaranteed")
    lines.append("> future returns and do not reflect broker execution slippage or real-money fills.")

    content = "\n".join(lines)
    report_file = getattr(args, "report_file", None)
    if report_file:
        path = Path(report_file)
        path.write_text(content, encoding="utf-8")
        print(f"Report written to {path.resolve()}")
    else:
        print(content)
    return EXIT_OK


def command_dashboard(args: argparse.Namespace, config: Config, db: Database, repos: Repositories) -> int:
    """Launch the Phase 6 desktop terminal or optional web dashboard."""
    use_web = getattr(args, "web", False)
    if use_web:
        dashboard_path = PROJECT_ROOT / "ui" / "dashboard.py"
        print("Launching optional Streamlit web dashboard...")
        print(f"Target script: {dashboard_path}")
        print("Command: streamlit run ui/dashboard.py")
        import subprocess
        try:
            subprocess.run([sys.executable, "-m", "streamlit", "run", str(dashboard_path)], check=True)
            return EXIT_OK
        except FileNotFoundError:
            print("Error: streamlit executable not found. Install with: pip install streamlit", file=sys.stderr)
            return EXIT_ERROR
        except Exception as exc:
            print(f"Error running streamlit: {exc}", file=sys.stderr)
            return EXIT_ERROR

    # Default: Native Institutional Desktop Dashboard
    from app.ui.desktop import QuantDeckDesktopApp
    print(f"Starting {config.app_name} Desktop Terminal (v{__version__}, Phase {__phase__})...")
    print("Zero live order-execution safety enforced.")
    app = QuantDeckDesktopApp(config, db, repos)
    app.run()
    return EXIT_OK



# ===========================================================================
# Helpers
# ===========================================================================
def _valid_timeframe_or_error(raw: str) -> str | int:
    """Return the normalised timeframe, or a process exit code on failure."""
    key = normalize_timeframe(raw)
    if key not in TIMEFRAMES:
        print(f"Unsupported timeframe {raw!r}. Supported: {', '.join(TIMEFRAMES)}")
        return EXIT_CONFIG
    return key


def _digits_for(repos: Repositories, symbol: str) -> int:
    row = repos.symbols.get(symbol)
    if row is not None and row["digits"] is not None:
        return int(row["digits"])
    return 5


# ===========================================================================
# Entry point
# ===========================================================================
def run(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not getattr(args, "command", None):
        parser.print_help()
        return EXIT_OK

    _make_stdout_resilient()

    try:
        config = load_config(args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    configure_logging(
        "WARNING" if args.quiet else config.log_level_name,
        config.log_path,
        secrets=config.secrets(),
        force=True,
    )

    logger.info("=" * 70)
    logger.info(
        "%s %s starting (command=%s, phase=%s).",
        config.app_name,
        __version__,
        args.command,
        __phase__,
    )
    if not config.env_file_loaded:
        logger.warning(
            "No .env file loaded (looked for %s). Using defaults and the process "
            "environment. Copy .env.example to .env to configure QuantDeck.",
            config.env_file,
        )
    logger.debug("Configuration: %s", config.safe_summary())

    db: Database | None = None
    try:
        db, repos = open_database(config)
        return int(args.handler(args, config, db, repos))
    except ConfigError as exc:
        logger.error("Configuration error: %s", exc)
        print(f"Configuration error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except DatabaseError as exc:
        logger.exception("Database error")
        print(f"Database error: {exc}", file=sys.stderr)
        return EXIT_DATABASE
    except MT5Error as exc:
        logger.exception("MT5 error")
        print(f"MT5 error: {exc}", file=sys.stderr)
        return EXIT_MT5
    except QuantDeckError as exc:
        logger.exception("QuantDeck error")
        print(f"Error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return EXIT_ERROR
    except Exception as exc:  # unexpected: log the traceback, show a short message
        logger.exception("Unexpected error")
        print(
            f"Unexpected error: {type(exc).__name__}: {exc}\n"
            f"See {config.log_path} for the full traceback.",
            file=sys.stderr,
        )
        return EXIT_ERROR
    finally:
        if db is not None:
            db.close()
        logger.info("%s finished.", config.app_name)


def main() -> None:  # pragma: no cover - thin wrapper
    raise SystemExit(run())


if __name__ == "__main__":
    main()
