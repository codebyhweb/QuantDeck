"""Tests for Phase 5 Preflight Service and System Integrity Checks."""

from __future__ import annotations

import os
from pathlib import Path
import pytest

from app.config import Config
from app.database.connection import Database
from app.database.repositories import Repositories
from app.database.schema import SCHEMA_VERSION, create_schema
from app.services.preflight_service import PreflightService


@pytest.fixture
def temp_db(tmp_path: Path) -> Database:
    db_file = tmp_path / "test_preflight.db"
    db = Database(db_file)
    db.connect()
    create_schema(db)
    yield db
    db.close()


@pytest.fixture
def test_config(tmp_path: Path, temp_db: Database) -> Config:
    return Config(
        database_path=temp_db.path,
        symbols=("EURUSD", "GBPUSD"),
        log_path=tmp_path / "test.log",
    )


def test_preflight_python_version(test_config: Config, temp_db: Database) -> None:
    repos = Repositories.create(temp_db)
    service = PreflightService(test_config, temp_db, repos)
    check = service._check_python_version()
    assert check.status == "OK"
    assert "Python 3." in check.message


def test_preflight_disk_space(test_config: Config, temp_db: Database) -> None:
    repos = Repositories.create(temp_db)
    service = PreflightService(test_config, temp_db, repos)
    check = service._check_disk_space()
    assert check.status in ("OK", "WARN")
    assert "MB free" in check.message or "free" in check.message


def test_preflight_schema_and_integrity(test_config: Config, temp_db: Database) -> None:
    repos = Repositories.create(temp_db)
    service = PreflightService(test_config, temp_db, repos)

    schema_check = service._check_database_schema()
    assert schema_check.status == "OK"
    assert f"schema version {SCHEMA_VERSION}" in schema_check.message

    integrity_check = service._check_database_integrity()
    assert integrity_check.status == "OK"
    assert "passed" in integrity_check.message


def test_preflight_safety_audit(test_config: Config, temp_db: Database) -> None:
    repos = Repositories.create(temp_db)
    service = PreflightService(test_config, temp_db, repos)

    safety_check = service._check_safety_no_order_submission()
    assert safety_check.status == "OK"
    assert "zero live order-execution endpoints" in safety_check.message


def test_preflight_learning_subsystem_baseline(test_config: Config, temp_db: Database) -> None:
    repos = Repositories.create(temp_db)
    service = PreflightService(test_config, temp_db, repos)

    learning_check = service._check_learning_subsystem()
    assert learning_check.status == "OK"
    assert "Baseline-only" in learning_check.message or "Active validated model" in learning_check.message


def test_preflight_end_to_end_report(test_config: Config, temp_db: Database) -> None:
    repos = Repositories.create(temp_db)
    service = PreflightService(test_config, temp_db, repos)

    report = service.run_preflight()
    assert report.app_name == test_config.app_name
    assert report.version == "5.0.0"
    assert len(report.checks) >= 6
    # Safety check must pass unconditionally
    assert any(c.name == "Safety Audit" and c.status == "OK" for c in report.checks)
