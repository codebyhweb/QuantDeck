"""Resource-management tests (Phase-1 QA: MT5 and SQLite lifecycle).

These pin down the guarantees that a crash, an exception or an early exit cannot
leak a terminal session or leave a half-open transaction behind.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from app.database.connection import Database
from app.database.repositories import Repositories
from app.database.schema import create_schema
from app.errors import DatabaseError, MT5Error, MT5UnavailableError
from app.mt5 import connection as mt5_connection
from app.mt5.connection import (
    MT5_AVAILABLE,
    MT5Connection,
    interpreter_summary,
    unavailable_reason,
)
from tests.conftest import MONDAY_MIDNIGHT, candle_series, make_config


# ---------------------------------------------------------------------------
# MT5 terminal lifecycle
# ---------------------------------------------------------------------------
class TestMT5ConnectionLifecycle:
    def test_shutdown_is_safe_before_initialisation(self, tmp_path: Path) -> None:
        connection = MT5Connection(make_config(tmp_path))

        connection.shutdown()  # must not raise

        assert connection.initialized is False

    def test_shutdown_is_idempotent(self, tmp_path: Path) -> None:
        connection = MT5Connection(make_config(tmp_path))

        connection.shutdown()
        connection.shutdown()
        connection.shutdown()

        assert connection.initialized is False

    def test_status_queries_are_safe_when_not_initialised(self, tmp_path: Path) -> None:
        connection = MT5Connection(make_config(tmp_path))

        assert connection.initialized is False
        assert connection.is_connected() is False
        assert connection.terminal_info() is None
        assert connection.account_info() is None
        assert connection.version() is None

    def test_require_connected_refuses_when_not_initialised(self, tmp_path: Path) -> None:
        connection = MT5Connection(make_config(tmp_path))

        with pytest.raises(MT5Error):
            connection.require_connected()

    @pytest.mark.skipif(MT5_AVAILABLE, reason="only meaningful where the MT5 package cannot load")
    def test_initialize_failure_leaves_the_connection_closed(self, tmp_path: Path) -> None:
        connection = MT5Connection(make_config(tmp_path))

        with pytest.raises(MT5UnavailableError):
            connection.initialize()

        assert connection.initialized is False
        connection.shutdown()  # must remain safe after a failed initialise

    def test_context_manager_shuts_down_even_when_the_body_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connection = MT5Connection(make_config(tmp_path))
        # Stub out the terminal handshake: this test is about the lifecycle
        # contract, not about whether MT5 happens to be installed.
        monkeypatch.setattr(connection, "initialize", lambda: None)
        shutdown_calls: list[bool] = []
        monkeypatch.setattr(connection, "shutdown", lambda: shutdown_calls.append(True))

        with pytest.raises(RuntimeError):
            with connection:
                raise RuntimeError("boom inside the session")

        assert shutdown_calls == [True], "the terminal session must be closed on the error path"

    def test_failed_initialize_cleans_up_its_own_partial_state(self, tmp_path: Path) -> None:
        # initialize() calls shutdown() itself when mt5.initialize() succeeded but
        # the terminal could not be interrogated, so __exit__ never being reached
        # (because __enter__ raised) cannot leak a session.
        import inspect

        from app.mt5 import connection as connection_module

        source = inspect.getsource(connection_module.MT5Connection.initialize)
        assert "self.shutdown()" in source, "the partial-initialisation path must clean up"
        assert connection_module.MT5Connection.__exit__ is not None

    def test_context_manager_does_not_swallow_exceptions(self, tmp_path: Path) -> None:
        connection = MT5Connection(make_config(tmp_path))

        handled = connection.__exit__(ValueError, ValueError("x"), None)

        assert handled is False, "__exit__ must return False so exceptions propagate"

    def test_last_error_is_always_readable(self, tmp_path: Path) -> None:
        connection = MT5Connection(make_config(tmp_path))

        code, message = connection.last_error()

        assert isinstance(code, int) and isinstance(message, str)

    def test_secrets_never_reach_the_error_text(self, tmp_path: Path) -> None:
        config = make_config(
            tmp_path,
            MT5_LOGIN="113801072",
            MT5_PASSWORD="super-secret-password",
            MT5_SERVER="MetaQuotes-Demo",
        )
        connection = MT5Connection(config)

        assert "super-secret-password" not in connection.error_text()
        assert "super-secret-password" not in str(config.safe_summary())


# ---------------------------------------------------------------------------
# SQLite lifecycle
# ---------------------------------------------------------------------------
class TestDatabaseLifecycle:
    def test_close_is_idempotent(self, tmp_path: Path) -> None:
        database = Database(tmp_path / "x.db")
        database.connect()

        database.close()
        database.close()

        assert database.connected is False

    def test_context_manager_closes_even_when_the_body_raises(self, tmp_path: Path) -> None:
        database = Database(tmp_path / "x.db")

        with pytest.raises(RuntimeError):
            with database:
                create_schema(database)
                raise RuntimeError("boom")

        assert database.connected is False

    def test_lazy_connect_on_first_statement(self, tmp_path: Path) -> None:
        database = Database(tmp_path / "x.db")

        assert database.connected is False
        create_schema(database)  # opens implicitly

        assert database.connected is True
        database.close()

    def test_operations_after_close_reconnect_cleanly(self, tmp_path: Path) -> None:
        database = Database(tmp_path / "x.db")
        database.connect()
        create_schema(database)
        Repositories.create(database).candles.upsert_many(
            "EURUSD", "M15", candle_series(MONDAY_MIDNIGHT, 3)
        )
        database.close()

        # The wrapper re-opens on demand rather than raising on a dead handle.
        assert Repositories.create(database).candles.count("EURUSD", "M15") == 3
        database.close()

    def test_transaction_depth_recovers_after_a_failed_nested_transaction(
        self, tmp_path: Path
    ) -> None:
        database = Database(tmp_path / "x.db")
        database.connect()
        create_schema(database)

        with pytest.raises(RuntimeError):
            with database.transaction():
                with database.transaction():
                    raise RuntimeError("inner failure")

        # A leaked depth counter would make this transaction a silent no-op.
        with database.transaction():
            database.execute(
                "INSERT INTO schema_info (key, value) VALUES ('after_failure', 'ok')"
            )

        row = database.query_one("SELECT value FROM schema_info WHERE key = 'after_failure'")
        assert row is not None and row["value"] == "ok"
        database.close()

    def test_failed_transaction_leaves_no_partial_writes(self, tmp_path: Path) -> None:
        database = Database(tmp_path / "x.db")
        database.connect()
        create_schema(database)
        repos = Repositories.create(database)

        with pytest.raises(RuntimeError):
            with database.transaction():
                repos.candles.upsert_many("EURUSD", "M15", candle_series(MONDAY_MIDNIGHT, 5))
                raise RuntimeError("abort")

        assert repos.candles.count() == 0
        assert database.integrity_check() == "ok"
        database.close()

    def test_repeated_open_close_cycles_do_not_corrupt(self, tmp_path: Path) -> None:
        path = tmp_path / "cycle.db"
        for _ in range(5):
            with Database(path) as database:
                create_schema(database)
                Repositories.create(database).candles.upsert_many(
                    "EURUSD", "M15", candle_series(MONDAY_MIDNIGHT, 10)
                )

        with Database(path) as database:
            assert Repositories.create(database).candles.count("EURUSD", "M15") == 10
            assert database.integrity_check() == "ok"

    def test_unusable_database_path_raises_a_clean_database_error(self, tmp_path: Path) -> None:
        # A path whose parent is a *file* cannot be created; the failure must be a
        # DatabaseError with a readable message, not an OSError escaping the CLI.
        blocker = tmp_path / "not-a-directory"
        blocker.write_text("x", encoding="utf-8")
        database = Database(blocker / "nested" / "x.db")

        with pytest.raises(DatabaseError) as excinfo:
            database.connect()

        assert "database" in str(excinfo.value).lower()


# ---------------------------------------------------------------------------
# Diagnosing an unusable MetaTrader5 install
# ---------------------------------------------------------------------------
class TestUnavailableDiagnostics:
    """The message must name the remedy, not just the symptom.

    This is not cosmetic. An earlier version said only "a code-integrity policy is
    blocking this, see the README", while the README then advised switching off
    Smart App Control - a one-way Windows change. The actual fix is to build the
    environment with a Python release whose MT5 wheel Windows already trusts, and
    the message has to say so, because this error is where the user lands.
    """

    def test_interpreter_summary_reports_the_running_interpreter(self) -> None:
        summary = interpreter_summary()

        assert f"Python {sys.version_info.major}.{sys.version_info.minor}" in summary
        assert sys.executable in summary

    def test_available_short_circuits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mt5_connection, "MT5_AVAILABLE", True)

        assert unavailable_reason() == "MetaTrader5 is available."

    def test_missing_package_reports_the_import_error_and_interpreter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(mt5_connection, "MT5_AVAILABLE", False)
        monkeypatch.setattr(
            mt5_connection,
            "MT5_IMPORT_ERROR",
            ModuleNotFoundError("No module named 'MetaTrader5'"),
        )

        reason = unavailable_reason()

        assert "No module named 'MetaTrader5'" in reason
        assert interpreter_summary() in reason
        # A plain missing package is not a policy problem; do not claim it is.
        assert "code-integrity policy" not in reason

    def test_policy_block_names_the_python_version_remedy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(mt5_connection, "MT5_AVAILABLE", False)
        monkeypatch.setattr(
            mt5_connection,
            "MT5_IMPORT_ERROR",
            ImportError(
                "DLL load failed while importing _core: "
                "An Application Control policy has blocked this file"
            ),
        )

        reason = unavailable_reason()

        assert "code-integrity policy" in reason
        assert "separate native wheel" in reason
        assert "scripts/create_venv.ps1" in reason
        assert "no Windows security change" in reason
        assert interpreter_summary() in reason

    def test_no_import_error_is_still_reported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mt5_connection, "MT5_AVAILABLE", False)
        monkeypatch.setattr(mt5_connection, "MT5_IMPORT_ERROR", None)

        assert "unknown import error" in unavailable_reason()
