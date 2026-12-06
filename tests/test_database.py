"""Database layer tests (Phase-1 requirement 26, "Database tests")."""

from __future__ import annotations

import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest

from app.database.connection import Database
from app.database.repositories import (
    STATUS_FAILED,
    STATUS_RUNNING,
    STATUS_SUCCESS,
    Repositories,
)
from app.database.schema import ALL_TABLES, SCHEMA_VERSION, create_schema, get_schema_version
from app.errors import DatabaseError
from tests.conftest import MONDAY_MIDNIGHT, candle_series, ts


# ---------------------------------------------------------------------------
# Creation and schema
# ---------------------------------------------------------------------------
class TestDatabaseCreation:
    def test_file_and_schema_are_created(self, tmp_path: Path) -> None:
        path = tmp_path / "nested" / "quantdeck.db"
        assert not path.exists()

        db = Database(path)
        db.connect()
        create_schema(db)

        assert path.exists()
        assert set(ALL_TABLES).issubset(set(db.table_names()))
        assert db.integrity_check() == "ok"
        assert get_schema_version(db) == SCHEMA_VERSION
        db.close()

    def test_schema_creation_is_idempotent(self, tmp_path: Path) -> None:
        db = Database(tmp_path / "quantdeck.db")
        db.connect()
        create_schema(db)
        create_schema(db)  # must not raise
        assert get_schema_version(db) == SCHEMA_VERSION
        db.close()

    def test_records_survive_reopening(self, tmp_path: Path) -> None:
        path = tmp_path / "quantdeck.db"
        with Database(path) as db:
            create_schema(db)
            Repositories.create(db).candles.upsert_many(
                "EURUSD", "M15", candle_series(MONDAY_MIDNIGHT, 3)
            )

        with Database(path) as db:
            assert Repositories.create(db).candles.count("EURUSD", "M15") == 3

    def test_candles_unique_index_exists(self, db: Database) -> None:
        indexes = {row["name"] for row in db.query("SELECT name FROM sqlite_master WHERE type='index'")}
        # The UNIQUE constraint must be backed by a real index (no separate
        # duplicate index is created - see app/database/schema.py).
        assert any("uq_candles" in name or "sqlite_autoindex_candles" in name for name in indexes)


# ---------------------------------------------------------------------------
# Candle storage
# ---------------------------------------------------------------------------
class TestCandleRepository:
    def test_insert_new_candles(self, repos: Repositories) -> None:
        records = candle_series(MONDAY_MIDNIGHT, 10)
        counts = repos.candles.upsert_many("EURUSD", "M15", records)

        assert counts.inserted == 10
        assert counts.updated == 0
        assert counts.unchanged == 0
        assert counts.total == 10
        assert repos.candles.count("EURUSD", "M15") == 10

    def test_duplicate_insert_is_prevented(self, repos: Repositories) -> None:
        records = candle_series(MONDAY_MIDNIGHT, 10)
        repos.candles.upsert_many("EURUSD", "M15", records)
        counts = repos.candles.upsert_many("EURUSD", "M15", records)

        assert counts.inserted == 0
        assert counts.updated == 0
        assert counts.unchanged == 10
        assert repos.candles.count("EURUSD", "M15") == 10, "re-insert must not duplicate rows"

    def test_duplicates_within_a_single_batch_are_collapsed(self, repos: Repositories) -> None:
        records = candle_series(MONDAY_MIDNIGHT, 3)
        counts = repos.candles.upsert_many("EURUSD", "M15", [*records, *records])

        assert counts.inserted == 3
        assert repos.candles.count("EURUSD", "M15") == 3

    def test_changed_values_update_the_existing_row(self, repos: Repositories) -> None:
        records = candle_series(MONDAY_MIDNIGHT, 3)
        repos.candles.upsert_many("EURUSD", "M15", records)

        # Simulate the last candle having been fetched while still forming.
        revised = [dict(record) for record in records]
        revised[-1]["close"] = 9.99999
        revised[-1]["high"] = 9.99999
        counts = repos.candles.upsert_many("EURUSD", "M15", revised)

        assert counts.inserted == 0
        assert counts.updated == 1
        assert counts.unchanged == 2
        assert repos.candles.count("EURUSD", "M15") == 3

        stored = repos.candles.latest_candles("EURUSD", "M15", limit=1)[0]
        assert stored.close == pytest.approx(9.99999)

    def test_candles_are_isolated_per_symbol_and_timeframe(self, repos: Repositories) -> None:
        records = candle_series(MONDAY_MIDNIGHT, 5)
        repos.candles.upsert_many("EURUSD", "M15", records)
        repos.candles.upsert_many("EURUSD", "H1", records)
        repos.candles.upsert_many("GBPUSD", "M15", records)

        assert repos.candles.count("EURUSD", "M15") == 5
        assert repos.candles.count("EURUSD", "H1") == 5
        assert repos.candles.count("GBPUSD", "M15") == 5
        assert repos.candles.count() == 15

    def test_latest_and_earliest_timestamps(self, repos: Repositories) -> None:
        records = candle_series(MONDAY_MIDNIGHT, 6)
        repos.candles.upsert_many("EURUSD", "M15", records)

        assert repos.candles.latest_timestamp("EURUSD", "M15") == MONDAY_MIDNIGHT + timedelta(minutes=75)
        assert repos.candles.earliest_timestamp("EURUSD", "M15") == MONDAY_MIDNIGHT
        assert repos.candles.latest_timestamp("EURUSD", "H1") is None

    def test_latest_candles_are_returned_oldest_first(self, repos: Repositories) -> None:
        repos.candles.upsert_many("EURUSD", "M15", candle_series(MONDAY_MIDNIGHT, 20))

        rows = repos.candles.latest_candles("EURUSD", "M15", limit=5)

        assert len(rows) == 5
        assert [row.timestamp for row in rows] == sorted(row.timestamp for row in rows)
        assert rows[-1].timestamp == MONDAY_MIDNIGHT + timedelta(minutes=15 * 19)

    def test_timestamps_can_be_filtered_by_range(self, repos: Repositories) -> None:
        repos.candles.upsert_many("EURUSD", "M15", candle_series(MONDAY_MIDNIGHT, 10))

        rows = repos.candles.timestamps(
            "EURUSD",
            "M15",
            start=MONDAY_MIDNIGHT + timedelta(minutes=30),
            end=MONDAY_MIDNIGHT + timedelta(minutes=60),
        )

        assert rows == [
            MONDAY_MIDNIGHT + timedelta(minutes=30),
            MONDAY_MIDNIGHT + timedelta(minutes=45),
            MONDAY_MIDNIGHT + timedelta(minutes=60),
        ]

    def test_summary_groups_by_symbol_and_timeframe(self, repos: Repositories) -> None:
        repos.candles.upsert_many("EURUSD", "M15", candle_series(MONDAY_MIDNIGHT, 4))
        repos.candles.upsert_many("XAUUSD", "H1", candle_series(MONDAY_MIDNIGHT, 2, step=timedelta(hours=1)))

        summary = {(row["symbol"], row["timeframe"]): row["candles"] for row in repos.candles.summary()}

        assert summary == {("EURUSD", "M15"): 4, ("XAUUSD", "H1"): 2}

    def test_latest_overall_candle(self, repos: Repositories) -> None:
        repos.candles.upsert_many("EURUSD", "M15", candle_series(MONDAY_MIDNIGHT, 3))
        repos.candles.upsert_many("GBPUSD", "H1", candle_series(MONDAY_MIDNIGHT, 5, step=timedelta(hours=1)))

        latest = repos.candles.latest_overall()

        assert latest is not None
        assert latest["symbol"] == "GBPUSD"
        assert latest["timeframe"] == "H1"

    def test_empty_batch_is_a_no_op(self, repos: Repositories) -> None:
        counts = repos.candles.upsert_many("EURUSD", "M15", [])
        assert counts.total == 0
        assert repos.candles.count() == 0

    def test_unsupported_timeframe_is_never_stored(self, repos: Repositories) -> None:
        # The CHECK constraint generated from app.timeframes rejects 'M7'.
        # INSERT OR IGNORE swallows the violation rather than aborting a long
        # sync, so the observable contract is "nothing is stored" plus a
        # non-zero `discarded` count that the caller can report.
        counts = repos.candles.upsert_many("EURUSD", "M7", candle_series(MONDAY_MIDNIGHT, 1))

        assert counts.inserted == 0
        assert counts.discarded == 1
        assert repos.candles.count() == 0

    def test_database_rejects_structurally_invalid_candles(self, repos: Repositories) -> None:
        # Defence in depth: a direct write that bypasses Python validation is
        # refused outright by the CHECK constraints.
        with pytest.raises(DatabaseError):
            repos.db.execute(
                """
                INSERT INTO candles
                    (symbol, timeframe, timestamp, open, high, low, close,
                     tick_volume, spread, real_volume, created_at)
                VALUES ('EURUSD', 'M15', '2026-10-05 00:00:00', 1.10, 1.05, 1.09, 1.06, 1, 1, 0,
                        '2026-10-05 00:00:00')
                """
            )


# ---------------------------------------------------------------------------
# Symbol storage
# ---------------------------------------------------------------------------
class TestSymbolRepository:
    def _row(self, symbol: str = "EURUSD", description: str = "Euro vs US Dollar") -> dict:
        return {
            "symbol": symbol,
            "description": description,
            "base_currency": "EUR",
            "quote_currency": "USD",
            "currency_base": "EUR",
            "currency_profit": "USD",
            "digits": 5,
            "point": 0.00001,
            "trade_tick_size": 0.00001,
            "trade_tick_value": 1.0,
            "volume_min": 0.01,
            "volume_max": 100.0,
            "volume_step": 0.01,
            "is_visible": True,
            "is_selected": True,
        }

    def test_upsert_and_read_back(self, repos: Repositories) -> None:
        assert repos.symbols.upsert_many([self._row()]) == 1

        stored = repos.symbols.get("EURUSD")
        assert stored is not None
        assert stored["description"] == "Euro vs US Dollar"
        assert stored["digits"] == 5
        assert stored["is_visible"] == 1
        assert stored["last_updated_at"] is not None
        assert repos.symbols.count() == 1

    def test_upsert_updates_instead_of_duplicating(self, repos: Repositories) -> None:
        repos.symbols.upsert_many([self._row(description="Old")])
        repos.symbols.upsert_many([self._row(description="New")])

        assert repos.symbols.count() == 1
        stored = repos.symbols.get("EURUSD")
        assert stored is not None and stored["description"] == "New"

    def test_missing_symbol_returns_none(self, repos: Repositories) -> None:
        assert repos.symbols.get("NOPE") is None


# ---------------------------------------------------------------------------
# Tick snapshots
# ---------------------------------------------------------------------------
class TestTickRepository:
    def _tick(self, time_msc: int, bid: float = 1.1) -> dict:
        return {
            "timestamp": MONDAY_MIDNIGHT,
            "bid": bid,
            "ask": bid + 0.00002,
            "last": bid,
            "volume": 3,
            "time_msc": time_msc,
            "flags": 6,
            "volume_real": 0.0,
        }

    def test_save_and_read_latest(self, repos: Repositories) -> None:
        repos.ticks.save("EURUSD", self._tick(1_700_000_000_000))

        latest = repos.ticks.latest("EURUSD")
        assert latest is not None
        assert latest["bid"] == pytest.approx(1.1)
        assert latest["received_at"] is not None

    def test_repeated_identical_ticks_do_not_duplicate(self, repos: Repositories) -> None:
        tick = self._tick(1_700_000_000_000)
        repos.ticks.save("EURUSD", tick)
        repos.ticks.save("EURUSD", tick)

        assert repos.ticks.count("EURUSD") == 1

    def test_prune_keeps_only_the_newest_snapshots(self, repos: Repositories) -> None:
        for index in range(10):
            repos.ticks.save("EURUSD", self._tick(1_700_000_000_000 + index, bid=1.1 + index / 1000))

        removed = repos.ticks.prune("EURUSD", keep=3)

        assert removed == 7
        assert repos.ticks.count("EURUSD") == 3


# ---------------------------------------------------------------------------
# Sync-run audit trail
# ---------------------------------------------------------------------------
class TestSyncRunRepository:
    def test_run_lifecycle_is_recorded(self, repos: Repositories) -> None:
        run_id = repos.sync_runs.start(
            "EURUSD",
            "M15",
            requested_from=MONDAY_MIDNIGHT,
            requested_to=MONDAY_MIDNIGHT + timedelta(days=1),
        )

        running = repos.sync_runs.recent(1)[0]
        assert running["status"] == STATUS_RUNNING
        assert running["completed_at"] is None

        repos.sync_runs.finish(
            run_id,
            status=STATUS_SUCCESS,
            rows_received=100,
            rows_inserted=90,
            rows_updated=10,
        )

        finished = repos.sync_runs.recent(1)[0]
        assert finished["id"] == run_id
        assert finished["status"] == STATUS_SUCCESS
        assert finished["rows_received"] == 100
        assert finished["rows_inserted"] == 90
        assert finished["rows_updated"] == 10
        assert finished["completed_at"] is not None
        assert repos.sync_runs.count() == 1

    def test_failed_run_stores_the_reason(self, repos: Repositories) -> None:
        run_id = repos.sync_runs.start("NOPE", "M15")
        repos.sync_runs.finish(run_id, status=STATUS_FAILED, error_message="symbol not found")

        row = repos.sync_runs.recent(1)[0]
        assert row["status"] == STATUS_FAILED
        assert row["error_message"] == "symbol not found"

    def test_status_counts(self, repos: Repositories) -> None:
        first = repos.sync_runs.start("EURUSD", "M15")
        repos.sync_runs.finish(first, status=STATUS_SUCCESS)
        second = repos.sync_runs.start("GBPUSD", "M15")
        repos.sync_runs.finish(second, status=STATUS_FAILED, error_message="boom")

        counts = {row["status"]: row["runs"] for row in repos.sync_runs.status_counts()}
        assert counts == {STATUS_SUCCESS: 1, STATUS_FAILED: 1}


# ---------------------------------------------------------------------------
# Transactions
# ---------------------------------------------------------------------------
class TestTransactions:
    def test_transaction_rolls_back_on_error(self, db: Database) -> None:
        repos = Repositories.create(db)

        with pytest.raises(RuntimeError):
            with db.transaction():
                repos.candles.upsert_many("EURUSD", "M15", candle_series(MONDAY_MIDNIGHT, 2))
                raise RuntimeError("simulated failure mid-sync")

        assert repos.candles.count() == 0, "a failed transaction must not persist partial data"

    def test_nested_transactions_join_the_outer_one(self, db: Database) -> None:
        repos = Repositories.create(db)

        with db.transaction():
            repos.sync_runs.start("EURUSD", "M15")
            with db.transaction():
                repos.sync_runs.start("GBPUSD", "M15")

        assert repos.sync_runs.count() == 2

    def test_sql_errors_are_wrapped(self, db: Database) -> None:
        with pytest.raises(DatabaseError):
            db.execute("SELECT * FROM a_table_that_does_not_exist")

    def test_row_factory_exposes_column_names(self, db: Database) -> None:
        row = db.query_one("SELECT 1 AS answer")
        assert row is not None
        assert row["answer"] == 1
        assert db.scalar("SELECT COUNT(*) FROM sqlite_master") > 0
        assert db.scalar("SELECT 1 WHERE 0", default="fallback") == "fallback"
        assert isinstance(db.connection, sqlite3.Connection)

    def test_memory_database_is_supported(self) -> None:
        db = Database(":memory:")
        db.connect()
        create_schema(db)
        assert db.table_names()
        assert db.file_size_bytes() is None
        db.close()

    def test_timestamp_write_read_round_trip(self, repos: Repositories) -> None:
        moment = ts(2026, 10, 5, 13, 45)
        repos.candles.upsert_many("EURUSD", "M15", candle_series(moment, 1))

        stored = repos.candles.latest_timestamp("EURUSD", "M15")

        assert stored == moment
        assert stored is not None and stored.tzinfo is not None
