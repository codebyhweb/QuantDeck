"""Tests for Phase 5 Process Lock and Monitoring Service."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
import pytest

from app.config import Config
from app.database.connection import Database
from app.database.repositories import Repositories
from app.database.schema import create_schema
from app.monitoring.lock import ProcessLock, ProcessLockError
from app.services.monitoring_service import MonitoringService
from app.timeutils import utc_now


@pytest.fixture
def temp_db(tmp_path: Path) -> Database:
    db_file = tmp_path / "test_monitor.db"
    db = Database(db_file)
    db.connect()
    create_schema(db)
    yield db
    db.close()


@pytest.fixture
def test_config(tmp_path: Path, temp_db: Database) -> Config:
    return Config(
        database_path=temp_db.path,
        symbols=("EURUSD",),
        log_path=tmp_path / "test.log",
    )


# ---------------------------------------------------------------------------
# ProcessLock Tests
# ---------------------------------------------------------------------------
def test_process_lock_acquire_and_release(tmp_path: Path) -> None:
    lock_file = tmp_path / "quantdeck.lock"
    lock = ProcessLock(lock_file)

    assert not lock_file.exists()
    with lock:
        assert lock_file.exists()
        pid_str = lock_file.read_text().strip().split(":")[0]
        assert int(pid_str) == os.getpid()

    assert not lock_file.exists()


def test_process_lock_duplicate_prevented(tmp_path: Path) -> None:
    lock_file = tmp_path / "quantdeck.lock"
    lock1 = ProcessLock(lock_file)
    lock2 = ProcessLock(lock_file)

    with lock1:
        with pytest.raises(ProcessLockError) as exc_info:
            lock2.acquire()
        assert "holds the lockfile" in str(exc_info.value).lower() or "another" in str(exc_info.value).lower()
        assert str(os.getpid()) in str(exc_info.value)


def test_process_lock_stale_recovery(tmp_path: Path) -> None:
    lock_file = tmp_path / "quantdeck.lock"
    # Write a nonexistent PID (e.g., 999999)
    lock_file.write_text("999999:0.0", encoding="utf-8")

    lock = ProcessLock(lock_file)
    # Must reclaim stale lock without error
    with lock:
        assert lock_file.exists()
        pid_str = lock_file.read_text().strip().split(":")[0]
        assert int(pid_str) == os.getpid()

    assert not lock_file.exists()


def test_process_lock_is_locked(tmp_path: Path) -> None:
    lock_file = tmp_path / "quantdeck.lock"
    assert ProcessLock.is_locked(lock_file) == (False, None)

    # Stale lock with dead PID
    lock_file.write_text("999999:0.0", encoding="utf-8")
    assert ProcessLock.is_locked(lock_file) == (False, None)

    # Active lock with current PID
    lock_file.write_text(f"{os.getpid()}:12345.0", encoding="utf-8")
    assert ProcessLock.is_locked(lock_file) == (True, os.getpid())



# ---------------------------------------------------------------------------
# MonitoringService Tests
# ---------------------------------------------------------------------------
def test_monitoring_service_memory_seeding(test_config: Config, temp_db: Database) -> None:
    repos = Repositories.create(temp_db)
    # Seed a signal in DB
    ts = datetime(2026, 10, 26, 8, 0, tzinfo=timezone.utc)
    repos.signals.save({
        "symbol": "EURUSD",
        "timeframe": "M15",
        "strategy_name": test_config.signal.strategy_name,
        "strategy_version": test_config.signal.strategy_version,
        "signal_type": "BUY",
        "signal_score": 80,
        "candle_timestamp": ts,
        "reference_entry_price": 1.10000,
        "stop_loss": 1.09800,
        "take_profit": 1.10400,
        "explanation": "Seed test signal",
        "context_json": "{}",
    })

    service = MonitoringService(test_config, temp_db, repos)
    service._seed_processed_memory(["EURUSD"])

    key = ("EURUSD", "M15")
    assert key in service._decided_candles
    assert service._decided_candles[key] == ts


def test_monitoring_service_deduplication(test_config: Config, temp_db: Database) -> None:
    from datetime import timedelta
    repos = Repositories.create(temp_db)

    # 5 candles ending in the past so they are definitely closed
    end_time = utc_now() - timedelta(minutes=30)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    for i in range(5):
        candle_ts = end_time - timedelta(minutes=15 * (4 - i))
        temp_db.execute(
            """
            INSERT INTO candles (symbol, timeframe, timestamp, open, high, low, close, tick_volume, spread, real_volume, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 100, 15, 0, ?)
            """,
            ("EURUSD", "M15", candle_ts.strftime("%Y-%m-%d %H:%M:%S"),
             1.1000, 1.1020, 1.0990, 1.1010, now_str)
        )

    service = MonitoringService(test_config, temp_db, repos)

    # First pass: processes closed candle
    new_closed = service._process_closed_candles(["EURUSD"])
    assert new_closed == 1
    assert service.stats.closed_bars_detected == 1

    # Second pass immediately without new candles: deduplicated, returns 0
    new_closed_again = service._process_closed_candles(["EURUSD"])
    assert new_closed_again == 0
    assert service.stats.closed_bars_detected == 1


def test_monitoring_service_responsive_shutdown(test_config: Config, temp_db: Database) -> None:
    repos = Repositories.create(temp_db)
    service = MonitoringService(test_config, temp_db, repos, poll_interval_sec=5.0)

    # Request stop before running
    service.request_stop()
    stats = service.run(symbols=["EURUSD"], max_iterations=1, sync_mt5=False)
    assert stats.cycles_completed <= 1
