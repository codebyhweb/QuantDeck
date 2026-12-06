"""CLI tests for Phase 3 backtest commands.

Requirements:
47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 82, 83.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import main
from app.database.connection import Database
from app.database.repositories import Repositories
from app.database.schema import create_schema
from main import (
    EXIT_CONFIG,
    EXIT_ERROR,
    EXIT_OK,
    build_parser,
    run,
)
from tests.conftest import candle_series, scenario_frames

UTC = timezone.utc


def write_env_file(tmp_path: Path, **overrides: str) -> Path:
    """A complete .env pointing at a scratch database."""
    values = {
        "APP_NAME": "QuantDeck",
        "SYMBOLS": "EURUSD",
        "DEFAULT_TIMEFRAME": "M15",
        "SYNC_TIMEFRAMES": "M15,H1,H4",
        "SIGNAL_TIMEFRAME": "M15",
        "CONTEXT_TIMEFRAMES": "H4,H1",
        "DATABASE_PATH": str(tmp_path / "cli_bt.db"),
        "LOG_PATH": str(tmp_path / "cli_bt.log"),
        "LOG_LEVEL": "WARNING",
    }
    values.update(overrides)
    text = "\n".join(f"{key}={value}" for key, value in values.items()) + "\n"
    path = tmp_path / "cli_bt.env"
    path.write_text(text, encoding="utf-8")
    return path


def seed_database(tmp_path: Path) -> None:
    """Seed scratch database with enough candles for backtest."""
    database = Database(tmp_path / "cli_bt.db")
    database.connect()
    try:
        create_schema(database)
        repos = Repositories.create(database)
        # Add market symbol row so spec is resolved cleanly
        repos.symbols.upsert_many([
            {
                "symbol": "EURUSD",
                "digits": 5,
                "point": 0.00001,
                "trade_tick_size": 0.00001,
                "trade_tick_value": 1.0,
                "volume_min": 0.01,
                "volume_max": 100.0,
                "volume_step": 0.01,
                "currency_base": "EUR",
                "currency_profit": "USD",
                "is_visible": 1,
                "is_selected": 1,
            }
        ])

        start = datetime(2025, 6, 1, 0, 0, tzinfo=UTC)
        # 600 H4 bars = 100 days
        h4_bars = candle_series(start, 600, step=timedelta(hours=4), base=1.1000)
        repos.candles.upsert_many("EURUSD", "H4", h4_bars)

        # 2400 H1 bars
        h1_bars = candle_series(start, 2400, step=timedelta(hours=1), base=1.1000)
        repos.candles.upsert_many("EURUSD", "H1", h1_bars)

        # 9600 M15 bars
        m15_bars = candle_series(start, 9600, step=timedelta(minutes=15), base=1.1000)
        repos.candles.upsert_many("EURUSD", "M15", m15_bars)
    finally:
        database.close()


class TestParserRegistration:
    def test_backtest_commands_are_registered(self) -> None:
        help_text = build_parser().format_help()
        for cmd in (
            "backtest",
            "backtest-all",
            "backtests",
            "backtest-report",
            "backtest-trades",
        ):
            assert cmd in help_text

    def test_backtest_subcommand_flags(self) -> None:
        parser = build_parser()
        # Parse arguments with custom backtest flags
        args = parser.parse_args([
            "backtest",
            "EURUSD",
            "M15",
            "--start", "2025-08-01",
            "--end", "2025-08-15",
            "--initial-balance", "5000",
            "--lot-size", "0.02",
            "--spread-model", "average",
            "--slippage-points", "1.5",
            "--json",
        ])
        assert args.command == "backtest"
        assert args.symbol == "EURUSD"
        assert args.timeframe == "M15"
        assert args.start == "2025-08-01"
        assert args.end == "2025-08-15"
        assert args.initial_balance == 5000.0
        assert args.lots == 0.02
        assert args.spread_model == "average"
        assert args.slippage == 1.5
        assert args.json is True


class TestBacktestCLIExecution:
    def test_backtests_empty_database(self, tmp_path: Path, capsys) -> None:
        env = write_env_file(tmp_path)
        database = Database(tmp_path / "cli_bt.db")
        database.connect()
        create_schema(database)
        database.close()

        code = run(["--env-file", str(env), "backtests"])
        assert code == EXIT_OK
        captured = capsys.readouterr()
        assert "No backtest runs found" in captured.out or "BACKTEST RUNS" in captured.out

    def test_backtest_invalid_date_range(self, tmp_path: Path, capsys) -> None:
        env = write_env_file(tmp_path)
        database = Database(tmp_path / "cli_bt.db")
        database.connect()
        create_schema(database)
        database.close()

        # End is before start
        code = run([
            "--env-file", str(env),
            "backtest", "EURUSD", "M15",
            "--start", "2025-08-15",
            "--end", "2025-08-01",
        ])
        assert code in (EXIT_CONFIG, EXIT_ERROR)
        captured = capsys.readouterr()
        combined = captured.out + captured.err
        assert "before" in combined.lower() or "empty" in combined.lower()

    def test_backtest_nonexistent_report_returns_error(self, tmp_path: Path, capsys) -> None:
        env = write_env_file(tmp_path)
        database = Database(tmp_path / "cli_bt.db")
        database.connect()
        create_schema(database)
        database.close()

        code = run(["--env-file", str(env), "backtest-report", "nonexistent-uuid"])
        assert code == EXIT_ERROR
        captured = capsys.readouterr()
        combined = captured.out + captured.err
        assert "not found" in combined.lower()

    def test_backtest_nonexistent_trades_returns_error(self, tmp_path: Path, capsys) -> None:
        env = write_env_file(tmp_path)
        database = Database(tmp_path / "cli_bt.db")
        database.connect()
        create_schema(database)
        database.close()

        code = run(["--env-file", str(env), "backtest-trades", "nonexistent-uuid"])
        assert code == EXIT_ERROR
        captured = capsys.readouterr()
        combined = captured.out + captured.err
        assert "not found" in combined.lower()

    def test_full_backtest_flow(self, tmp_path: Path, capsys) -> None:
        env = write_env_file(tmp_path)
        seed_database(tmp_path)

        # 1. Run backtest
        code = run([
            "--env-file", str(env),
            "backtest", "EURUSD", "M15",
            "--start", "2025-08-01",
            "--end", "2025-08-05",
            "--initial-balance", "1000",
            "--lot-size", "0.01",
        ])
        assert code == EXIT_OK
        out_bt = capsys.readouterr().out
        assert "QuantDeck Backtest" in out_bt or "BACKTEST SUMMARY" in out_bt
        assert "EURUSD" in out_bt

        # 2. List backtests
        code = run(["--env-file", str(env), "backtests"])
        assert code == EXIT_OK
        out_list = capsys.readouterr().out
        assert "EURUSD" in out_list

        # Extract UUID from the list
        lines = [line.strip() for line in out_list.splitlines() if "EURUSD" in line]
        assert len(lines) >= 1
        run_uuid = lines[0].split()[0]

        # 3. View backtest report
        code = run(["--env-file", str(env), "backtest-report", run_uuid])
        assert code == EXIT_OK
        out_rep = capsys.readouterr().out
        assert "QuantDeck Backtest" in out_rep or "PERFORMANCE" in out_rep

        # 4. View backtest trades
        code = run(["--env-file", str(env), "backtest-trades", run_uuid])
        assert code == EXIT_OK
        out_tr = capsys.readouterr().out
        assert ("TRADES" in out_tr or "No simulated trades" in out_tr)

    def test_backtest_json_output(self, tmp_path: Path, capsys) -> None:
        env = write_env_file(tmp_path)
        seed_database(tmp_path)

        code = run([
            "--env-file", str(env),
            "backtest", "EURUSD", "M15",
            "--start", "2025-08-01",
            "--end", "2025-08-05",
            "--json",
        ])
        assert code == EXIT_OK
        captured = capsys.readouterr().out
        assert "{" in captured and "}" in captured
        assert '"run_uuid"' in captured or '"metrics"' in captured or '"symbol"' in captured
