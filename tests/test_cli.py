"""CLI tests: exit codes, argument handling and output on a local database.

Commands that need a live terminal are exercised only for their *failure*
behaviour, so this module passes whether or not MT5 is usable on the machine.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import main
from main import EXIT_CONFIG, EXIT_DATABASE, EXIT_ERROR, EXIT_MT5, EXIT_OK, run
from app.database.connection import Database
from app.database.repositories import Repositories
from app.database.schema import SCHEMA_VERSION, create_schema
from app.timeutils import to_db
from tests.conftest import MONDAY_MIDNIGHT, candle_series

#: Exit codes that mean "we could not reach a terminal", which is expected when
#: no MT5 terminal is available to the test run.
_MT5_DEPENDENT_CODES = {EXIT_OK, EXIT_MT5, EXIT_ERROR, EXIT_DATABASE}


def write_env_file(tmp_path: Path, **overrides: str) -> Path:
    values = {
        "APP_NAME": "QuantDeck",
        "SYMBOLS": "EURUSD,GBPUSD",
        "DATABASE_PATH": str(tmp_path / "cli.db"),
        "LOG_PATH": str(tmp_path / "cli.log"),
        "DEFAULT_TIMEFRAME": "M15",
        "SYNC_TIMEFRAMES": "M15",
        "HISTORY_DAYS": "30",
        "LOG_LEVEL": "ERROR",
    }
    values.update(overrides)
    env_file = tmp_path / ".env"
    env_file.write_text("\n".join(f"{key}={value}" for key, value in values.items()) + "\n", encoding="utf-8")
    return env_file


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert run([]) == EXIT_OK
    assert "usage" in capsys.readouterr().out.lower()


def test_version_flag_exits_cleanly() -> None:
    with pytest.raises(SystemExit) as excinfo:
        run(["--version"])
    assert excinfo.value.code == 0


class TestConfigurationFailures:
    def test_missing_symbols_returns_the_config_exit_code(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("APP_NAME=QuantDeck\n", encoding="utf-8")

        exit_code = run(["db-status", "--env-file", str(env_file)])

        assert exit_code == EXIT_CONFIG
        assert "SYMBOLS" in capsys.readouterr().err

    def test_unknown_env_file_still_uses_defaults(self, tmp_path: Path) -> None:
        # No .env at all and no SYMBOLS anywhere -> a clear configuration error,
        # not a stack trace.
        exit_code = run(["db-status", "--env-file", str(tmp_path / "absent.env")])
        assert exit_code == EXIT_CONFIG


class TestLocalCommands:
    def test_db_status_creates_and_reports_the_database(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)

        exit_code = run(["db-status", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert exit_code == EXIT_OK
        assert "Database Status: OK" in output
        # Derived from the constant: bumping the schema must not require editing
        # this test, and hardcoding it hid the version from anyone reading it.
        assert f"Schema version:  {SCHEMA_VERSION}" in output
        assert "Candle records:" in output
        assert (tmp_path / "cli.db").exists()

    def test_init_db_is_idempotent(self, tmp_path: Path) -> None:
        env_file = write_env_file(tmp_path)

        assert run(["init-db", "--env-file", str(env_file)]) == EXIT_OK
        assert run(["init-db", "--env-file", str(env_file)]) == EXIT_OK

    def test_candles_on_an_empty_database(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        env_file = write_env_file(tmp_path)

        exit_code = run(["candles", "EURUSD", "M15", "--env-file", str(env_file)])

        assert exit_code == EXIT_OK
        assert "No stored candles" in capsys.readouterr().out

    def test_candles_rejects_an_unsupported_timeframe(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)

        exit_code = run(["candles", "EURUSD", "M7", "--env-file", str(env_file)])

        assert exit_code == EXIT_CONFIG
        assert "Unsupported timeframe" in capsys.readouterr().out

    def test_gaps_on_an_empty_database(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        env_file = write_env_file(tmp_path)

        exit_code = run(["gaps", "EURUSD", "M15", "--env-file", str(env_file)])

        assert exit_code == EXIT_OK
        assert "Nothing to analyse" in capsys.readouterr().out

    def test_candles_prints_stored_rows(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        run(["init-db", "--env-file", str(env_file)])

        # Seed the same database the CLI will open.
        from app.database.connection import Database
        from app.database.repositories import Repositories
        from tests.conftest import MONDAY_MIDNIGHT, candle_series

        with Database(tmp_path / "cli.db") as db:
            Repositories.create(db).candles.upsert_many(
                "EURUSD", "M15", candle_series(MONDAY_MIDNIGHT, 3)
            )

        exit_code = run(["candles", "EURUSD", "M15", "--limit", "5", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert exit_code == EXIT_OK
        assert "2026-10-05 00:00:00" in output
        assert "TIMESTAMP (UTC)" in output


# ---------------------------------------------------------------------------
# Gap reporting: a scheduled session break is not data loss
# ---------------------------------------------------------------------------
def _candle(timestamp: datetime, index: int) -> dict[str, object]:
    """One structurally valid M15 candle record."""
    price = 1.1000 + index * 0.0001
    return {
        "timestamp": timestamp,
        "open": price,
        "high": price + 0.0020,
        "low": price - 0.0020,
        "close": price,
        "tick_volume": 100,
        "spread": 10,
        "real_volume": 0,
    }


def _daily_break_records(days: int) -> list[dict[str, object]]:
    """M15 bars with exactly one identical session break per day.

    A trading day is 00:00-19:45 followed by 21:45-23:45, so the only gap in the
    series is 20:00-21:30 - the shape an instrument with its own session
    schedule produces every single day.
    """
    records: list[dict[str, object]] = []
    for day in range(days):
        base = datetime(2026, 3, 2, tzinfo=timezone.utc) + timedelta(days=day)
        for index in range(80):
            records.append(_candle(base + timedelta(minutes=15 * index), index))
        for index in range(9):
            records.append(_candle(base + timedelta(minutes=15 * (index + 87)), index))
    return records


def _seed_candles(tmp_path: Path, records: list[dict[str, object]]) -> None:
    with Database(tmp_path / "cli.db") as db:
        create_schema(db)
        Repositories.create(db).candles.upsert_many("EURUSD", "M15", records)


class TestGapReporting:
    """Regression tests for the false-alarm defect found on real XAUUSD data.

    XAUUSD takes a daily break at 20:00-21:45 UTC, so the stored series contains
    one gap per day forever. All of them were reported as UNEXPECTED MISSING
    DATA - about 250 rows a year - and a genuine two-bar hole went unnoticed in
    the middle of them. A shape recurring on many days is now reported
    separately; a one-off hole is still flagged.
    """

    def test_a_daily_session_break_is_not_reported_as_data_loss(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        _seed_candles(tmp_path, _daily_break_records(8))

        exit_code = run(["gaps", "EURUSD", "M15", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert exit_code == EXIT_OK
        assert re.search(r"Unexpected gaps:\s+0\b", output), output
        assert "RECURRING BREAKS" in output
        assert "recurring break (seen on" in output
        # Re-prioritised, not discarded: the count is still visible.
        assert re.search(r"Gaps found:\s+[1-9]", output), output

    def test_a_one_off_hole_is_still_reported_as_unexpected(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        hole = {
            datetime(2026, 3, 4, 10, 0, tzinfo=timezone.utc),
            datetime(2026, 3, 4, 10, 15, tzinfo=timezone.utc),
        }
        records = [record for record in _daily_break_records(8) if record["timestamp"] not in hole]
        _seed_candles(tmp_path, records)

        exit_code = run(["gaps", "EURUSD", "M15", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert exit_code == EXIT_OK
        assert re.search(r"Unexpected gaps:\s+1\b", output), output
        assert "UNEXPECTED MISSING DATA" in output
        assert "2026-03-04 10:00" in output
        assert "Missing bars (real):   2" in output, output

    def test_the_assumptions_text_describes_the_current_rules(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        _seed_candles(tmp_path, _daily_break_records(8))

        run(["gaps", "EURUSD", "M15", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert "Friday at/after 20:00 UTC" in output
        assert "repeats on 5 or more distinct days" in output


class TestCandleFreshness:
    """A closed bar is only usable once a sync has read it after it closed."""

    def _seed(self, tmp_path: Path, *, completed_at: datetime | None) -> None:
        with Database(tmp_path / "cli.db") as db:
            create_schema(db)
            repos = Repositories.create(db)
            repos.candles.upsert_many("EURUSD", "M15", candle_series(MONDAY_MIDNIGHT, 5))
            if completed_at is not None:
                repos.db.execute(
                    "INSERT INTO data_sync_runs "
                    "(symbol, timeframe, status, started_at, completed_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        "EURUSD",
                        "M15",
                        "success",
                        to_db(completed_at - timedelta(minutes=1)),
                        to_db(completed_at),
                    ),
                )

    def test_a_sync_after_the_close_is_reported_final(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        self._seed(tmp_path, completed_at=datetime(2030, 1, 1, tzinfo=timezone.utc))

        exit_code = run(["db-status", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert exit_code == EXIT_OK
        assert "Candle freshness" in output
        assert "entry bar" in output
        assert "-> final" in output

    def test_a_sync_before_the_close_is_reported_stale(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        self._seed(tmp_path, completed_at=datetime(2026, 1, 1, tzinfo=timezone.utc))

        run(["db-status", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert "STALE - run sync-history" in output

    def test_no_sync_record_is_reported_as_unconfirmed(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        self._seed(tmp_path, completed_at=None)

        run(["db-status", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert "unconfirmed (no sync record)" in output

    def test_a_symbol_with_no_candles_says_so(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        self._seed(tmp_path, completed_at=None)

        run(["db-status", "--env-file", str(env_file)])

        # GBPUSD is configured but has no candles at all.
        output = capsys.readouterr().out
        assert "GBPUSD" in output
        assert "no closed bar stored yet" in output


class TestMt5DependentCommands:
    def test_health_reports_a_status_and_a_valid_exit_code(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)

        exit_code = run(["health", "--env-file", str(env_file)])
        output = capsys.readouterr().out

        assert exit_code in _MT5_DEPENDENT_CODES
        assert "Health Check" in output
        assert "Status:" in output
        # The database half is always real and always reported.
        assert "Database:" in output

    def test_tick_without_a_terminal_fails_gracefully(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)

        exit_code = run(["tick", "EURUSD", "--env-file", str(env_file)])
        captured = capsys.readouterr()

        assert exit_code in _MT5_DEPENDENT_CODES
        # A short message, never a raw traceback.
        assert "Traceback" not in captured.out
        assert "Traceback" not in captured.err

    def test_sync_history_without_a_terminal_returns_mt5_exit_code(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)

        exit_code = run(["sync-history", "--env-file", str(env_file)])
        captured = capsys.readouterr()

        assert exit_code in _MT5_DEPENDENT_CODES
        assert "Traceback" not in captured.err


class TestDependencyGuard:
    """Running under the wrong interpreter must explain itself.

    A machine with several Pythons installed makes it easy to launch main.py with
    one that lacks the dependencies, which used to produce a bare
    ModuleNotFoundError traceback naming an unrelated module.
    """

    def test_nothing_is_missing_in_the_project_environment(self) -> None:
        assert main._missing_packages() == []

    def test_reports_a_package_this_interpreter_cannot_import(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            main, "REQUIRED_PACKAGES", ("dotenv", "quantdeck-package-that-does-not-exist")
        )

        assert main._missing_packages() == ["quantdeck-package-that-does-not-exist"]

    def test_metatrader5_is_not_required(self) -> None:
        # app.mt5.connection guards its import on purpose, so commands that never
        # touch the terminal must keep working without the package installed.
        assert "MetaTrader5" not in main.REQUIRED_PACKAGES
