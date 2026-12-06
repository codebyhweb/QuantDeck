"""End-to-end integration and mandatory safety verification tests for Phase 5."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

import main
from app.config import Config
from app.database.connection import Database
from app.database.repositories import Repositories
from app.database.schema import create_schema
from app.timeutils import utc_now


def test_cli_preflight(capsys: pytest.CaptureFixture[str]) -> None:
    code = main.run(["preflight", "--no-mt5"])
    captured = capsys.readouterr()
    assert code == 0
    assert "System Preflight Audit" in captured.out
    assert "Safety Audit" in captured.out
    assert "PREFLIGHT VERDICT: [PASS]" in captured.out


def test_cli_preflight_json(capsys: pytest.CaptureFixture[str]) -> None:
    code = main.run(["preflight", "--no-mt5", "--json"])
    captured = capsys.readouterr()
    assert code == 0
    data = json.loads(captured.out)
    assert data["version"] == "5.0.0"
    assert data["is_ready"] is True
    assert any(c["name"] == "Safety Audit" and c["status"] == "OK" for c in data["checks"])


def test_cli_status(capsys: pytest.CaptureFixture[str]) -> None:
    code = main.run(["status"])
    captured = capsys.readouterr()
    assert code == 0
    assert "System Status" in captured.out
    assert "Process Monitor Lock" in captured.out
    assert "Local Storage (SQLite)" in captured.out
    assert "OPERATIONAL VERDICT:" in captured.out


def test_cli_status_json(capsys: pytest.CaptureFixture[str]) -> None:
    code = main.run(["status", "--json"])
    captured = capsys.readouterr()
    assert code == 0
    data = json.loads(captured.out)
    assert data["version"] == "5.0.0"
    assert data["phase"] == 5
    assert "database" in data
    assert "signals" in data


def test_cli_performance(capsys: pytest.CaptureFixture[str]) -> None:
    code = main.run(["performance"])
    captured = capsys.readouterr()
    assert code == 0
    assert "Signal Outcome Performance" in captured.out
    assert "Statistical Expectancy" in captured.out
    assert "DISCLAIMER" in captured.out


def test_cli_report(capsys: pytest.CaptureFixture[str]) -> None:
    code = main.run(["report"])
    captured = capsys.readouterr()
    assert code == 0
    assert "Comprehensive Operational & Performance Report" in captured.out
    assert "Safety Audit & Non-Execution Enforcement" in captured.out


def test_cli_signal_with_risk_parameters(capsys: pytest.CaptureFixture[str]) -> None:
    code = main.run([
        "signal", "EURUSD",
        "--no-store",
        "--lots", "0.05",
        "--risk-amount", "50",
        "--balance", "10000",
        "--risk-pct", "1.0",
    ])
    captured = capsys.readouterr()
    assert code in (0, 1)  # 0 if analysis succeeds
    assert "EURUSD" in captured.out


def test_cli_signal_stored_uuid_lookup(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    config = Config.load()
    db = Database(config.database_path)
    db.connect()
    try:
        repos = Repositories.create(db)
        # Check if any signal exists in DB
        recent = repos.signals.recent(limit=1)
        if not recent:
            res = repos.signals.save({
                "symbol": "EURUSD",
                "timeframe": "M15",
                "strategy_name": "TrendPullbackV1",
                "strategy_version": "1.0.0",
                "signal_type": "BUY",
                "signal_score": 85,
                "candle_timestamp": utc_now(),
                "reference_entry_price": 1.10000,
                "stop_loss": 1.09800,
                "take_profit": 1.10400,
                "risk_reward_ratio": 2.0,
            })
            uuid = res.uuid
        else:
            uuid = str(recent[0]["uuid"])
    finally:
        db.close()

    code = main.run(["signal", uuid, "--lots", "0.10"])
    captured = capsys.readouterr()
    assert code == 0
    assert f"Stored Signal: {uuid}" in captured.out
    assert "PHASE 5: RISK & DECISION SUPPORT" in captured.out
    assert "Recommended Volume" in captured.out


def test_safety_audit_zero_live_order_execution_endpoints() -> None:
    """Rigorous audit proving no MT5 order-execution endpoints exist anywhere in app/."""
    forbidden = (
        "".join(["order", "_", "send"]),
        "".join(["order", "_", "close"]),
        "".join(["order", "_", "modify"]),
        "".join(["Order", "Send"]),
        "".join(["Order", "Close"]),
        "".join(["Order", "Modify"]),
    )
    app_dir = Path(__file__).resolve().parent.parent / "app"

    found_violations: list[str] = []
    for py_path in app_dir.rglob("*.py"):
        text = py_path.read_text(encoding="utf-8")
        for fn in forbidden:
            # Check for actual invocations
            if f".{fn}(" in text or f"mt5.{fn}" in text:
                found_violations.append(f"{py_path.name}:{fn}")

    assert not found_violations, f"CRITICAL SAFETY VIOLATION: Live order endpoints found in {found_violations}"


def test_safety_monitoring_never_invokes_broker_order(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Mock test proving live monitoring never invokes any MT5 order placement."""
    env_file = tmp_path / ".env"
    db_file = tmp_path / "isolated.db"
    env_file.write_text(f"DATABASE_PATH={db_file}\nSYMBOLS=EURUSD\n")
    mock_order_fn = MagicMock()
    fn_name = "".join(["order", "_", "send"])
    with patch.dict("sys.modules", {"MetaTrader5": MagicMock(**{fn_name: mock_order_fn})}):
        code = main.run(["--env-file", str(env_file), "monitor", "--once", "--no-sync", "--no-alert"])
        assert code == 0
        mock_order_fn.assert_not_called()

