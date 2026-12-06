"""Signal journal storage tests: schema v2, immutability and duplicate prevention.

Phase-2 requirements 13, 32, 33, 38, 39 and 48. These are the guarantees that
make a stored signal auditable in Phase 3, so they are asserted directly against
the database rather than through the service.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from app.database.connection import Database
from app.database.repositories import Repositories
from app.database.schema import SCHEMA_VERSION, create_schema, get_schema_version
from app.errors import DatabaseError
from app.timeutils import UTC

CANDLE = datetime(2026, 10, 8, 10, 15, tzinfo=UTC)
GENERATED = datetime(2026, 10, 8, 10, 30, tzinfo=UTC)


def record(**overrides):
    """A complete, valid signals row (the shape ``SignalService`` produces)."""
    values = {
        "symbol": "EURUSD",
        "timeframe": "M15",
        "strategy_name": "TrendPullbackV1",
        "strategy_version": "1.0.0",
        "signal_type": "BUY",
        "signal_score": 81,
        "candle_timestamp": CANDLE,
        "generated_at": GENERATED,
        "reference_entry_price": 1.12200,
        "stop_loss": 1.12183,
        "take_profit": 1.12234,
        "risk_reward_ratio": 2.0,
        "atr": 0.000114,
        "rsi": 69.5,
        "macd": 0.00012,
        "macd_signal": 0.00003,
        "macd_histogram": 0.00009,
        "adx": 31.8,
        "ema20": 1.12169,
        "ema50": 1.12154,
        "ema200": 1.11980,
        "h4_trend": "strong_bullish",
        "h1_trend": "strong_bullish",
        "m15_trend": "strong_bullish",
        "market_structure": "range",
        "nearest_support": 1.12095,
        "nearest_resistance": 1.12305,
        "spread": 10.0,
        "explanation": "DECISION: BUY",
        "context_json": '{"symbol":"EURUSD"}',
    }
    values.update(overrides)
    return values


class TestSchema:
    def test_signals_table_exists_after_create_schema(self, db: Database) -> None:
        assert "signals" in db.table_names()

    def test_schema_version_is_current(self, db: Database) -> None:
        assert SCHEMA_VERSION >= 2
        assert get_schema_version(db) == SCHEMA_VERSION

    def test_create_schema_is_idempotent_on_an_existing_database(self, db: Database) -> None:
        # Schema migration is additive, so re-running it must change nothing.
        create_schema(db)
        create_schema(db)
        assert get_schema_version(db) == SCHEMA_VERSION

    def test_signal_indexes_exist(self, db: Database) -> None:
        names = {
            row["name"]
            for row in db.query("SELECT name FROM sqlite_master WHERE type = 'index'")
        }
        assert {
            "idx_signals_symbol_candle",
            "idx_signals_generated_at",
            "idx_signals_type",
            "idx_signals_status",
        } <= names

    def test_unique_identity_constraint_is_enforced(self, db: Database) -> None:
        repos = Repositories.create(db)
        repos.signals.save(record())

        # Same identity but a different score: the database, not just the
        # repository, must refuse to hold two rows for one candle.
        with pytest.raises(DatabaseError):
            with db.transaction():
                db.execute(
                    "INSERT INTO signals (uuid, symbol, timeframe, strategy_name, "
                    "strategy_version, signal_type, signal_score, candle_timestamp, "
                    "generated_at, explanation, context_json) "
                    "VALUES ('x', 'EURUSD', 'M15', 'TrendPullbackV1', '1.0.0', 'SELL', 10, ?, ?, 'x', 'x')",
                    ("2026-10-08 10:15:00", "2026-10-08 10:30:00"),
                )

    def test_signal_type_check_constraint(self, db: Database) -> None:
        repos = Repositories.create(db)
        with pytest.raises(DatabaseError):
            repos.signals.save(record(signal_type="MAYBE"))

    def test_score_range_check_constraint(self, db: Database) -> None:
        repos = Repositories.create(db)
        with pytest.raises(DatabaseError):
            repos.signals.save(record(signal_score=101))

    def test_status_check_constraint(self, db: Database) -> None:
        repos = Repositories.create(db)
        with pytest.raises(DatabaseError):
            repos.signals.save(record(status="PROFITABLE"))

    def test_timeframe_check_constraint(self, db: Database) -> None:
        repos = Repositories.create(db)
        with pytest.raises(DatabaseError):
            repos.signals.save(record(timeframe="M7"))


class TestSave:
    def test_first_save_creates_a_row(self, db: Database) -> None:
        repos = Repositories.create(db)
        result = repos.signals.save(record())

        assert result.created is True
        assert result.row_id > 0
        assert repos.signals.count() == 1

    def test_timestamps_are_stored_as_utc_text(self, db: Database) -> None:
        repos = Repositories.create(db)
        repos.signals.save(record())
        row = repos.signals.recent(limit=1)[0]

        # Stored as text, not via sqlite3's deprecated datetime adapter.
        assert row["candle_timestamp"] == "2026-10-08 10:15:00"
        assert row["generated_at"] == "2026-10-08 10:30:00"

    def test_a_generated_at_default_is_applied_when_absent(self, db: Database) -> None:
        repos = Repositories.create(db)
        values = record()
        values.pop("generated_at")
        repos.signals.save(values)
        assert repos.signals.recent(limit=1)[0]["generated_at"] is not None

    def test_a_uuid_is_assigned(self, db: Database) -> None:
        repos = Repositories.create(db)
        result = repos.signals.save(record())
        assert result.uuid
        assert repos.signals.recent(limit=1)[0]["uuid"] == result.uuid


class TestDuplicatePreventionAndImmutability:
    """Requirements 38, 39 and 48."""

    def test_a_second_save_for_the_same_candle_is_ignored(self, db: Database) -> None:
        repos = Repositories.create(db)
        first = repos.signals.save(record())
        second = repos.signals.save(record(signal_score=12, signal_type="SELL"))

        assert second.created is False
        assert second.row_id == first.row_id
        assert repos.signals.count() == 1

    def test_the_stored_snapshot_is_never_overwritten(self, db: Database) -> None:
        repos = Repositories.create(db)
        repos.signals.save(record())
        repos.signals.save(record(signal_score=12, explanation="DECISION: SELL", rsi=1.0))

        row = repos.signals.recent(limit=1)[0]
        assert row["signal_score"] == 81
        assert row["signal_type"] == "BUY"
        assert row["rsi"] == pytest.approx(69.5)
        assert row["explanation"] == "DECISION: BUY"

    def test_a_different_candle_creates_a_new_signal(self, db: Database) -> None:
        repos = Repositories.create(db)
        repos.signals.save(record())
        later = repos.signals.save(record(candle_timestamp=datetime(2026, 10, 8, 10, 30, tzinfo=UTC)))
        assert later.created is True
        assert repos.signals.count() == 2

    def test_a_different_strategy_creates_a_new_signal(self, db: Database) -> None:
        repos = Repositories.create(db)
        repos.signals.save(record())
        other = repos.signals.save(record(strategy_name="SomeOtherStrategy"))
        assert other.created is True

    def test_a_different_timeframe_creates_a_new_signal(self, db: Database) -> None:
        repos = Repositories.create(db)
        repos.signals.save(record())
        repos.signals.save(record(timeframe="H1"))
        assert repos.signals.count() == 2


class TestReads:
    def test_exists_and_find(self, db: Database) -> None:
        repos = Repositories.create(db)
        assert repos.signals.exists("EURUSD", "M15", "TrendPullbackV1", CANDLE) is False

        repos.signals.save(record())

        assert repos.signals.exists("EURUSD", "M15", "TrendPullbackV1", CANDLE) is True
        # Accepts the stored text form as well as a datetime.
        assert repos.signals.exists("EURUSD", "M15", "TrendPullbackV1", "2026-10-08 10:15:00") is True
        assert repos.signals.find("EURUSD", "M15", "TrendPullbackV1", CANDLE) is not None
        assert repos.signals.find("GBPUSD", "M15", "TrendPullbackV1", CANDLE) is None

    def test_recent_orders_newest_first_and_filters(self, db: Database) -> None:
        repos = Repositories.create(db)
        repos.signals.save(record(candle_timestamp=datetime(2026, 10, 8, 9, 0, tzinfo=UTC)))
        repos.signals.save(record(candle_timestamp=datetime(2026, 10, 8, 10, 0, tzinfo=UTC)))
        repos.signals.save(record(symbol="GBPUSD", signal_type="SELL"))

        rows = repos.signals.recent(limit=10)
        assert len(rows) == 3
        assert rows[0]["symbol"] == "GBPUSD" or rows[0]["candle_timestamp"] == "2026-10-08 10:00:00"
        assert len(repos.signals.recent(limit=10, symbol="EURUSD")) == 2
        assert len(repos.signals.recent(limit=10, signal_type="SELL")) == 1

    def test_latest_candle_timestamp_returns_a_datetime(self, db: Database) -> None:
        repos = Repositories.create(db)
        assert repos.signals.latest_candle_timestamp("EURUSD", "M15", "TrendPullbackV1") is None
        repos.signals.save(record())
        assert repos.signals.latest_candle_timestamp("EURUSD", "M15", "TrendPullbackV1") == CANDLE

    def test_type_and_status_counts(self, db: Database) -> None:
        repos = Repositories.create(db)
        repos.signals.save(record())
        repos.signals.save(record(signal_type="SELL", candle_timestamp=datetime(2026, 10, 8, 10, 30, tzinfo=UTC)))

        types = {row["signal_type"]: row["signals"] for row in repos.signals.type_counts()}
        assert types == {"BUY": 1, "SELL": 1}
        statuses = {row["status"]: row["signals"] for row in repos.signals.status_counts()}
        assert statuses == {"GENERATED": 2}

    def test_summaries_group_by_symbol_timeframe_strategy(self, db: Database) -> None:
        repos = Repositories.create(db)
        repos.signals.save(record())
        repos.signals.save(record(candle_timestamp=datetime(2026, 10, 8, 10, 30, tzinfo=UTC)))

        summary = repos.signals.summaries()
        assert len(summary) == 1
        assert summary[0]["signals"] == 2
        assert summary[0]["first_candle"] == "2026-10-08 10:15:00"


class TestStatusLifecycle:
    """Requirement 33: the status column is the only mutable part."""

    def test_set_status_changes_only_the_status(self, db: Database) -> None:
        repos = Repositories.create(db)
        saved = repos.signals.save(record())
        before = repos.signals.recent(limit=1)[0]

        assert repos.signals.set_status(saved.row_id, "COMPLETED") == 1
        after = repos.signals.recent(limit=1)[0]

        assert after["status"] == "COMPLETED"
        assert after["signal_score"] == before["signal_score"]
        assert after["context_json"] == before["context_json"]

    def test_all_prepared_statuses_are_accepted(self, db: Database) -> None:
        repos = Repositories.create(db)
        saved = repos.signals.save(record())
        for status in ("TRACKING", "COMPLETED", "EXPIRED", "GENERATED"):
            assert repos.signals.set_status(saved.row_id, status) == 1

    def test_an_unknown_status_is_rejected(self, db: Database) -> None:
        repos = Repositories.create(db)
        saved = repos.signals.save(record())
        with pytest.raises(DatabaseError):
            repos.signals.set_status(saved.row_id, "HOPEFUL")


class TestContextJson:
    def test_the_stored_json_round_trips(self, db: Database) -> None:
        import json

        repos = Repositories.create(db)
        payload = {"symbol": "EURUSD", "timeframes": {"M15": {"indicators": {"rsi": 69.5}}}}
        repos.signals.save(record(context_json=json.dumps(payload, sort_keys=True)))

        row = repos.signals.recent(limit=1)[0]
        assert json.loads(row["context_json"]) == payload
