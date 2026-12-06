"""CLI tests for the Phase-2 signal commands.

Phase-2 requirements 34-38, 46 and 50. The commands are exercised through
``run()``, so argument parsing, exit codes, output and persistence are all
covered - including that Phase 1's commands still work alongside them.
"""

from __future__ import annotations

from datetime import datetime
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
from tests.conftest import scenario_frames

CANDLE = datetime(2026, 10, 8, 10, 15)
GENERATED = datetime(2026, 10, 8, 10, 30)


def write_env_file(tmp_path: Path, **overrides: str) -> Path:
    """A complete .env pointing at a scratch database."""
    values = {
        "APP_NAME": "QuantDeck",
        "SYMBOLS": "EURUSD",
        "DEFAULT_TIMEFRAME": "M15",
        "SYNC_TIMEFRAMES": "M15,H1,H4",
        "SIGNAL_TIMEFRAME": "M15",
        "CONTEXT_TIMEFRAMES": "H4,H1",
        "DATABASE_PATH": str(tmp_path / "cli.db"),
        "LOG_PATH": str(tmp_path / "cli.log"),
        "LOG_LEVEL": "WARNING",
    }
    values.update(overrides)
    text = "\n".join(f"{key}={value}" for key, value in values.items()) + "\n"
    path = tmp_path / "cli.env"
    path.write_text(text, encoding="utf-8")
    return path


def seed(tmp_path: Path, *, direction: int = 1) -> None:
    """Seed the scratch database with the deterministic scenario candles."""
    database = Database(tmp_path / "cli.db")
    database.connect()
    try:
        create_schema(database)
        repos = Repositories.create(database)
        for timeframe, frame in scenario_frames(direction).items():
            repos.candles.upsert_many("EURUSD", timeframe, frame.to_dict("records"))
    finally:
        database.close()


class TestParserRegistration:
    def test_phase_one_commands_are_still_present(self) -> None:
        help_text = build_parser().format_help()
        for command in (
            "health",
            "symbols",
            "tick",
            "sync-history",
            "candles",
            "gaps",
            "db-status",
            "init-db",
        ):
            assert command in help_text

    def test_phase_two_commands_are_registered(self) -> None:
        help_text = build_parser().format_help()
        for command in ("indicators", "signal", "scan", "watch", "signals"):
            assert command in help_text


class TestSignalCommand:
    def test_generates_stores_and_explains_a_signal(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)

        exit_code = run(["signal", "EURUSD", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert exit_code == EXIT_OK
        assert "DECISION: BUY" in output
        assert "SCORE BREAKDOWN" in output
        assert "reference entry" in output
        assert "Stored: signal row" in output
        assert "not a probability of profit" in output

    def test_the_signal_is_written_to_the_database(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)

        run(["signal", "EURUSD", "--env-file", str(env_file)])
        capsys.readouterr()

        database = Database(tmp_path / "cli.db")
        database.connect()
        try:
            repos = Repositories.create(database)
            assert repos.signals.count() == 1
            row = repos.signals.recent(limit=1)[0]
            assert row["symbol"] == "EURUSD"
            assert row["timeframe"] == "M15"
            assert row["signal_type"] == "BUY"
            assert row["status"] == "GENERATED"
        finally:
            database.close()

    def test_a_second_run_does_not_store_a_duplicate(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)

        run(["signal", "EURUSD", "--env-file", str(env_file)])
        capsys.readouterr()
        exit_code = run(["signal", "EURUSD", "--env-file", str(env_file)])
        output = capsys.readouterr().out

        assert exit_code == EXIT_OK
        assert "already existed" in output

        database = Database(tmp_path / "cli.db")
        database.connect()
        try:
            assert Repositories.create(database).signals.count() == 1
        finally:
            database.close()

    def test_no_store_analyses_without_writing(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)

        run(["signal", "EURUSD", "--no-store", "--env-file", str(env_file)])
        output = capsys.readouterr().out

        assert "Not stored (--no-store)" in output
        database = Database(tmp_path / "cli.db")
        database.connect()
        try:
            assert Repositories.create(database).signals.count() == 0
        finally:
            database.close()

    def test_missing_data_reports_an_error_without_a_traceback(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)

        exit_code = run(["signal", "EURUSD", "--env-file", str(env_file)])
        captured = capsys.readouterr()

        assert exit_code == EXIT_ERROR
        assert "sync-history" in captured.out + captured.err
        assert "Traceback" not in captured.err

    def test_an_unknown_symbol_reports_an_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)

        exit_code = run(["signal", "NOPE", "--env-file", str(env_file)])
        captured = capsys.readouterr()

        assert exit_code == EXIT_ERROR
        assert "No stored candles" in captured.out

    def test_an_unsupported_timeframe_is_a_configuration_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        exit_code = run(["signal", "EURUSD", "M7", "--env-file", str(env_file)])
        captured = capsys.readouterr()
        assert exit_code == EXIT_CONFIG
        assert "not a supported timeframe" in (captured.err + captured.out)


class TestScanCommand:
    def test_scans_and_reports_a_table(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)

        exit_code = run(["scan", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert exit_code == EXIT_OK
        assert "Market Scan" in output
        assert "EURUSD" in output
        assert "BUY" in output
        assert "SYMBOL" in output  # the header row

    def test_a_symbol_without_data_is_reported_but_does_not_abort_the_scan(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path, SYMBOLS="EURUSD,GBPUSD")
        seed(tmp_path)

        exit_code = run(["scan", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        # The scan is a report, so a failure for one instrument is not a failure
        # of the command.
        assert exit_code == EXIT_OK
        assert "ERROR" in output
        assert "No stored candles" in output
        assert "EURUSD" in output

    def test_symbols_option_overrides_the_configured_list(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path, SYMBOLS="GBPUSD")
        seed(tmp_path)

        run(["scan", "--symbols", "EURUSD", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert "EURUSD" in output
        assert "GBPUSD" not in output

    def test_scan_reports_that_nothing_is_stored_twice(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)

        run(["scan", "--env-file", str(env_file)])
        first = capsys.readouterr().out
        run(["scan", "--env-file", str(env_file)])
        second = capsys.readouterr().out

        assert "stored" in first
        assert "already stored" in second


class TestIndicatorsCommand:
    def test_prints_the_calculated_values(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)

        exit_code = run(["indicators", "EURUSD", "M15", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert exit_code == EXIT_OK
        assert "EMA_fast(20)" in output
        assert "RSI(14)" in output
        assert "ATR(14)" in output
        assert "ADX(14)" in output
        assert "TREND" in output
        assert "STRUCTURE" in output
        assert "LEVELS" in output

    def test_reports_when_no_candles_are_stored(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        exit_code = run(["indicators", "EURUSD", "M15", "--env-file", str(env_file)])
        assert exit_code == EXIT_OK
        assert "No stored candles" in capsys.readouterr().out

    def test_rejects_an_unsupported_timeframe(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        assert run(["indicators", "EURUSD", "M7", "--env-file", str(env_file)]) == EXIT_CONFIG


class TestSignalsCommand:
    def test_reports_an_empty_journal_helpfully(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        exit_code = run(["signals", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert exit_code == EXIT_OK
        assert "No stored signals" in output

    def test_lists_stored_signals(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)
        run(["signal", "EURUSD", "--env-file", str(env_file)])
        capsys.readouterr()

        exit_code = run(["signals", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert exit_code == EXIT_OK
        assert "Signal journal" in output
        assert "EURUSD" in output
        assert "BUY" in output
        assert "TrendPullbackV1" in output
        assert "TIME (UTC)" in output

    def test_filters_by_symbol(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)
        run(["signal", "EURUSD", "--env-file", str(env_file)])
        capsys.readouterr()

        run(["signals", "--symbol", "GBPUSD", "--env-file", str(env_file)])
        assert "No stored signals" in capsys.readouterr().out

    def test_limit_and_type_filters_are_accepted(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)
        run(["signal", "EURUSD", "--env-file", str(env_file)])
        capsys.readouterr()

        assert run(["signals", "--limit", "5", "--type", "BUY", "--env-file", str(env_file)]) == EXIT_OK
        assert "EURUSD" in capsys.readouterr().out


class TestWatchCommand:
    def test_once_pass_generates_and_stores_a_signal(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)

        exit_code = run(["watch", "--once", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert exit_code == EXIT_OK
        assert "DECISION: BUY" in output
        assert "Watch finished after 1 pass" in output

    def test_a_second_pass_does_not_repeat_the_same_candle(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Requirement 37/38: no signal spam. The candle timestamp is the identity.
        env_file = write_env_file(tmp_path)
        seed(tmp_path)

        run(["watch", "--once", "--env-file", str(env_file)])
        capsys.readouterr()
        run(["watch", "--once", "--env-file", str(env_file)])
        second = capsys.readouterr().out

        assert "no new closed candles" in second
        assert "DECISION" not in second

        database = Database(tmp_path / "cli.db")
        database.connect()
        try:
            assert Repositories.create(database).signals.count() == 1
        finally:
            database.close()

    def test_watch_with_no_data_says_so(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        exit_code = run(["watch", "--once", "--env-file", str(env_file)])
        assert exit_code == EXIT_OK
        assert "no new closed candles" in capsys.readouterr().out


class TestSyncFlagWiring:
    """``--sync`` must refresh candles *before* analysing.

    This matters because of a measured behaviour, not a preference: a bar can be
    captured by a sync while it is still forming, and a closed bar is only usable
    once a sync has read it after it closed. Without a refresh the engine refuses
    the bar rather than analysing partial prices.

    The refresh itself is patched out: these tests cover the wiring and the exit
    path, and must pass whether or not a terminal is reachable.
    """

    @staticmethod
    def _patch(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
        calls: list[tuple] = []

        def fake_refresh(config, symbols, settings, repos) -> None:  # noqa: ANN001
            calls.append((list(symbols), settings.signal_timeframe))

        monkeypatch.setattr(main, "_sync_before_scan", fake_refresh)
        return calls

    def test_signal_sync_refreshes_the_requested_symbol(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)
        calls = self._patch(monkeypatch)

        exit_code = run(["signal", "eurusd", "--sync", "--env-file", str(env_file)])

        assert exit_code == EXIT_OK
        assert calls == [(["EURUSD"], "M15")]
        assert "DECISION:" in capsys.readouterr().out

    def test_signal_without_sync_reads_stored_candles_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)
        calls = self._patch(monkeypatch)

        exit_code = run(["signal", "EURUSD", "--env-file", str(env_file)])

        assert exit_code == EXIT_OK
        assert calls == [], "analysis must not touch MT5 unless --sync was given"

    def test_scan_sync_refreshes_before_scanning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)
        calls = self._patch(monkeypatch)

        exit_code = run(["scan", "--sync", "--env-file", str(env_file)])

        assert exit_code == EXIT_OK
        assert calls == [(["EURUSD"], "M15")]

    def test_watch_sync_refreshes_on_the_pass(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)
        calls = self._patch(monkeypatch)

        exit_code = run(["watch", "--once", "--sync", "--env-file", str(env_file)])

        assert exit_code == EXIT_OK
        assert len(calls) == 1, "one refresh per pass"

    def test_watch_without_sync_makes_no_refresh_calls(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)
        calls = self._patch(monkeypatch)

        exit_code = run(["watch", "--once", "--env-file", str(env_file)])

        assert exit_code == EXIT_OK
        assert calls == []

    @pytest.mark.parametrize("command", ["signal", "scan", "watch"])
    def test_sync_is_a_registered_flag(self, command: str) -> None:
        parser = build_parser()
        argv = [command, "EURUSD", "--sync"] if command == "signal" else [command, "--sync"]

        args = parser.parse_args(argv)

        assert args.sync is True

    def test_watch_explains_the_consequence_of_omitting_sync(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)

        run(["watch", "--once", "--env-file", str(env_file)])

        output = capsys.readouterr().out
        assert "refused until a later sync-history run refreshes it" in output
        assert "Refreshing stored candles from MT5 on every pass" not in output


class TestPhaseOneCommandsStillWork:
    def test_db_status_reports_the_signals_section(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        exit_code = run(["db-status", "--env-file", str(env_file)])
        output = capsys.readouterr().out
        assert exit_code == EXIT_OK
        assert "Signals:" in output
        assert "(none)" in output

    def test_db_status_lists_signal_counts_once_populated(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env_file = write_env_file(tmp_path)
        seed(tmp_path)
        run(["signal", "EURUSD", "--env-file", str(env_file)])
        capsys.readouterr()

        run(["db-status", "--env-file", str(env_file)])
        output = capsys.readouterr().out
        assert "Signals:" in output
        assert "BUY" in output

    def test_init_db_reports_the_new_schema_version(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from app.database.schema import SCHEMA_VERSION

        env_file = write_env_file(tmp_path)
        assert run(["init-db", "--env-file", str(env_file)]) == EXIT_OK
        assert f"Schema version: {SCHEMA_VERSION}" in capsys.readouterr().out
