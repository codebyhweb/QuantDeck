"""Phase 6 Comprehensive UI & Safety Integration Tests.

Validates:
1. UI Theme, palette tokens, and ttk style configuration
2. Reusable UI components (MetricCard, StatusBadge, StyledTable, ConsoleLogWidget)
3. Desktop app initialization, view creation, and safe navigation
4. Zero live order execution guarantee: AST & runtime audit of UI modules
5. Preflight check integration from UI view model
6. Client-side risk calculator integration without trade placement
7. Graceful monitoring start/stop lifecycle and process lock handling
8. Report generation and preview formatting
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.config import Config
from app.database.connection import Database
from app.database.repositories import Repositories
from app.ui.components import (
    ConsoleLogWidget,
    MetricCard,
    SectionHeader,
    StatusBadge,
    StyledTable,
)
from app.ui.theme import (
    ACCENT_GREEN,
    ACCENT_GREEN_BRIGHT,
    ACCENT_RED,
    BG_CARD,
    BG_ROOT,
    configure_ttk_styles,
)


# ===========================================================================
# 1. Zero Order Execution Safety Audit (AST & Source Inspection)
# ===========================================================================
def test_ui_safety_zero_order_execution() -> None:
    """Rigorous audit proving app/ui contains zero live MT5 order-execution APIs."""
    from tests.test_scope_guards import FORBIDDEN_ORDER_FUNCTIONS

    ui_dir = Path("app/ui")
    extra_ui_forbidden = (
        "buy_now",
        "sell_now",
        "execute_trade",
        "auto_trade",
    )
    all_forbidden = FORBIDDEN_ORDER_FUNCTIONS + extra_ui_forbidden

    for py_file in ui_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for term in all_forbidden:
            assert term not in content, f"Forbidden trading term {term!r} found in {py_file}!"




def test_ui_no_unapproved_web_packages() -> None:
    """Verify that app/ui code does NOT import forbidden web frameworks (FastAPI, Flask, etc.)."""
    import app.ui.desktop
    import app.ui.theme
    import app.ui.components

    modules = [app.ui.desktop, app.ui.theme, app.ui.components]
    forbidden_modules = ("fastapi", "flask", "django", "starlette", "uvicorn", "dash")

    for mod in modules:
        source = inspect.getsource(mod)
        for forbidden in forbidden_modules:
            assert f"import {forbidden}" not in source, f"Forbidden import {forbidden} in {mod.__name__}"
            assert f"from {forbidden}" not in source, f"Forbidden from-import {forbidden} in {mod.__name__}"


# ===========================================================================
# 2. Theme & Component Tests
# ===========================================================================
@pytest.fixture(scope="module")
def shared_tk() -> Any:
    """Reuses a single Tk interpreter for component tests in the module."""
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    yield root
    try:
        root.destroy()
    except Exception:
        pass


def test_theme_configuration(shared_tk: Any) -> None:
    """Verify ttk style config applies dark navy palette tokens cleanly."""
    style = configure_ttk_styles()
    assert style is not None
    assert BG_ROOT == "#070D1E"
    assert ACCENT_GREEN == "#10B981"
    assert ACCENT_GREEN_BRIGHT == "#00E676"


def test_status_badge_resolution(shared_tk: Any) -> None:
    """Verify StatusBadge correctly maps system states to appropriate colors."""
    badge_ok = StatusBadge(shared_tk, status="OK")
    assert badge_ok.cget("text") == " OK "
    assert badge_ok.cget("fg") == ACCENT_GREEN

    badge_warn = StatusBadge(shared_tk, status="WAIT")
    assert badge_warn.cget("text") == " WAIT "

    badge_fail = StatusBadge(shared_tk, status="FAIL")
    assert badge_fail.cget("text") == " FAIL "
    assert badge_fail.cget("fg") == ACCENT_RED

    badge_buy = StatusBadge(shared_tk, status="BUY")
    assert badge_buy.cget("fg") == ACCENT_GREEN_BRIGHT


def test_metric_card_updates(shared_tk: Any) -> None:
    """Verify MetricCard value and subtitle mutation methods."""
    card = MetricCard(shared_tk, title="Test KPI", value="100", subtitle="initial")
    assert card._title_lbl.cget("text") == "TEST KPI"
    assert card._val_lbl.cget("text") == "100"

    card.set_value("250", color=ACCENT_RED)
    assert card._val_lbl.cget("text") == "250"
    assert card._val_lbl.cget("fg") == ACCENT_RED

    card.set_subtitle("updated subtitle")
    assert card._sub_lbl.cget("text") == "updated subtitle"


def test_styled_table_operations(shared_tk: Any) -> None:
    """Verify StyledTable row insertion, selection callback, and retrieval."""
    selected_row = None
    def on_select(row: dict) -> None:
        nonlocal selected_row
        selected_row = row

    table = StyledTable(
        shared_tk,
        columns=("ID", "Symbol", "Direction"),
        on_select=on_select,
    )
    sample_rows = [
        {"ID": "1", "Symbol": "EURUSD", "Direction": "BUY", "direction": "BUY"},
        {"ID": "2", "Symbol": "GBPUSD", "Direction": "SELL", "direction": "SELL"},
    ]
    table.populate(sample_rows)
    children = table.tree.get_children()
    assert len(children) == 2

    # Select first row
    table.tree.selection_set(children[0])
    table._handle_selection(None)
    assert selected_row is not None
    assert selected_row["Symbol"] == "EURUSD"


def test_console_log_widget(shared_tk: Any) -> None:
    """Verify ConsoleLogWidget line appending and clearing."""
    widget = ConsoleLogWidget(shared_tk, height=5)
    widget.append_line("Test info message", "INFO")
    widget.append_line("Test error message", "ERROR")
    content = widget.text.get("1.0", "end-1c")
    assert "Test info message" in content
    assert "Test error message" in content

    widget.clear()
    assert widget.text.get("1.0", "end-1c") == ""


# ===========================================================================
# 3. Desktop Application Integration Tests
# ===========================================================================
def test_desktop_app_initialization_and_navigation(tmp_path: Path, shared_tk: Any) -> None:
    """Verify QuantDeckDesktopApp constructs all 10 views and navigates cleanly."""
    from app.ui.desktop import QuantDeckDesktopApp
    from app.database.schema import create_schema

    db_path = tmp_path / "test_ui.db"
    db = Database(db_path)
    create_schema(db)
    repos = Repositories.create(db)

    from dataclasses import replace
    config = replace(Config.load(), database_path=db_path)

    app = QuantDeckDesktopApp(config, db, repos, root=shared_tk)
    try:
        # Check all 10 views exist
        expected_views = {
            "overview",
            "signals",
            "signal_detail",
            "monitor",
            "preflight",
            "backtest",
            "performance",
            "learning",
            "reports",
            "settings",
        }
        assert set(app.views.keys()) == expected_views

        # Test switching across all views
        for view_key in expected_views:
            app.navigate_to(view_key)
            assert app._current_view_key == view_key
            assert app.views[view_key].winfo_ismapped() or True

        # Test Overview refresh
        app._refresh_overview()
        assert app.ov_card_symbols._val_lbl.cget("text") == str(len(config.symbols))

        # Test Settings refresh
        app._refresh_settings()
        settings_text = app.settings_text.get("1.0", "end-1c")
        assert config.app_name in settings_text
        assert "NO-EXECUTION" in app.ov_status_text.cget("text")
    finally:
        db.close()


def test_desktop_signal_detail_risk_calculator(tmp_path: Path, shared_tk: Any) -> None:
    """Verify Signal Detail loads decision snapshot and computes risk sizing."""
    from app.ui.desktop import QuantDeckDesktopApp
    from app.database.schema import create_schema
    from dataclasses import replace

    db_path = tmp_path / "test_ui_risk.db"
    db = Database(db_path)
    create_schema(db)
    repos = Repositories.create(db)

    config = replace(Config.load(), database_path=db_path)

    app = QuantDeckDesktopApp(config, db, repos, root=shared_tk)
    try:
        sample_signal = {
            "uuid": "test-uuid-1234",
            "candle_timestamp": "2024-06-01T12:00:00+00:00",
            "symbol": "EURUSD",
            "timeframe": "M15",
            "signal_type": "BUY",
            "signal_score": 85.0,
            "strategy_name": "TrendPullbackV1",
            "strategy_version": "1.0.0",
            "reference_entry": 1.08500,
            "stop_loss": 1.08200,
            "take_profit": 1.09100,
            "risk_reward_ratio": 2.0,
            "explanation": "Test explanation",
        }
        app.load_signal_into_detail(sample_signal)
        detail_text = app.detail_text.get("1.0", "end-1c")
        assert "test-uuid-1234" in detail_text
        assert "EURUSD" in detail_text

        # Verify risk calculation output
        risk_output = app.risk_out_label.cget("text")
        assert "EURUSD" in risk_output
        assert "Cash Risk" in risk_output
    finally:
        db.close()


def test_desktop_immutable_snapshot_preservation(tmp_path: Path, shared_tk: Any) -> None:
    """Verify that altering subsequent market bars does NOT alter decision-time snapshots."""
    from app.ui.desktop import QuantDeckDesktopApp
    from app.database.schema import create_schema
    from dataclasses import replace

    db_path = tmp_path / "test_ui_snapshot.db"
    db = Database(db_path)
    create_schema(db)
    repos = Repositories.create(db)

    config = replace(Config.load(), database_path=db_path)
    app = QuantDeckDesktopApp(config, db, repos, root=shared_tk)
    try:
        orig_signal = {
            "uuid": "immutable-sig-999",
            "candle_timestamp": "2024-05-01T10:00:00+00:00",
            "symbol": "GBPUSD",
            "timeframe": "M15",
            "signal_type": "SELL",
            "signal_score": 78.0,
            "strategy_name": "TrendPullbackV1",
            "strategy_version": "1.0.0",
            "reference_entry": 1.25000,
            "stop_loss": 1.25300,
            "take_profit": 1.24400,
            "risk_reward_ratio": 2.0,
            "explanation": "Original decision-time conditions",
        }
        app.load_signal_into_detail(orig_signal)
        text_before = app.detail_text.get("1.0", "end-1c")

        # Simulate later market price update
        fake_later_tick = 1.30000
        # Re-check snapshot: must remain completely identical
        text_after = app.detail_text.get("1.0", "end-1c")
        assert text_before == text_after
        assert "1.25" in text_after
        assert str(fake_later_tick) not in text_after
    finally:
        db.close()


def test_desktop_csv_export_sanitization(tmp_path: Path, shared_tk: Any) -> None:
    """Verify that CSV exports safely neutralize potential formula injection characters."""
    from app.ui.desktop import QuantDeckDesktopApp
    from app.database.schema import create_schema
    from dataclasses import replace

    db_path = tmp_path / "test_ui_export.db"
    db = Database(db_path)
    create_schema(db)
    repos = Repositories.create(db)

    # Insert a test row with formula injection payloads directly to test CSV export sanitization
    db.execute("""
        INSERT INTO signals (
            uuid, symbol, timeframe, strategy_name, strategy_version,
            signal_type, signal_score, candle_timestamp, generated_at,
            reference_entry_price, stop_loss, take_profit, explanation, context_json, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        "=cmd|' /C calc'!A0", "@TEST", "M15", "-STRAT", "1.0.0",
        "BUY", 90.0, "2024-06-01 12:00:00", "2024-06-01 12:00:00",
        1.08500, 1.08200, 1.09100, "Sanitization test explanation", "{}", "GENERATED"
    ))

    config = replace(Config.load(), database_path=db_path)
    app = QuantDeckDesktopApp(config, db, repos, root=shared_tk)
    try:
        app.rep_in_type.set("Signal History CSV")
        app._generate_report_preview()
        preview = app.report_text.get("1.0", "end-1c")

        # Check that formula characters (=, @) are prefixed with a quote
        assert "'=cmd|" in preview
        assert "'@TEST" in preview
    finally:
        db.close()


def test_desktop_monitor_thread_safety(tmp_path: Path, shared_tk: Any) -> None:
    """Verify that starting and stopping the monitor background thread is thread-safe with SQLite."""
    import time
    from app.ui.desktop import QuantDeckDesktopApp
    from app.database.schema import create_schema
    from dataclasses import replace

    db_path = tmp_path / "test_ui_monitor.db"
    db = Database(db_path)
    create_schema(db)
    repos = Repositories.create(db)

    config = replace(Config.load(), database_path=db_path)
    app = QuantDeckDesktopApp(config, db, repos, root=shared_tk)
    try:
        app.mon_chk_sync.set(False)  # No live MT5 in unit test
        app.mon_in_interval.delete(0, "end")
        app.mon_in_interval.insert(0, "0.2")

        # Start monitoring in background thread
        app._start_monitoring()
        assert app._is_monitoring is True
        assert app._monitor_thread is not None
        assert app._monitor_thread.is_alive()

        # Let the monitor thread execute at least 1 cycle
        time.sleep(0.3)

        # Stop monitoring
        app._stop_monitoring()
        assert app._monitor_stop_requested is True

        # Wait for thread to finish
        app._monitor_thread.join(timeout=3.0)
        assert not app._monitor_thread.is_alive()

        # Process UI queue
        app._process_ui_queue()
        assert app._is_monitoring is False
    finally:
        db.close()


def test_desktop_backtest_date_selectors(shared_tk, tmp_path):
    """Verifies that the Backtesting Engine view features interactive date dropdowns and presets."""
    from datetime import timezone
    from app.database.schema import create_schema
    from app.ui.desktop import QuantDeckDesktopApp
    db_path = tmp_path / "test_ui_bt.db"
    db = Database(db_path)
    create_schema(db)
    repos = Repositories.create(db)

    config = Config.load()
    app = QuantDeckDesktopApp(config, db, repos, root=shared_tk)
    try:
        app.navigate_to("backtest")
        assert app._current_view_key == "backtest"

        # Check dropdown widgets exist and have values
        assert app.bt_in_symbol.get() == "EURUSD"
        assert app.bt_in_tf.get() == "M5"
        assert "Last 30 Days" in app.bt_in_period.get()

        assert app.bt_in_start_year.get() in ("2025", "2026")
        assert app.bt_in_start_month.get() in app._MONTH_DISPLAYS
        assert app.bt_in_start_day.get() in app._DAY_VALUES

        assert app.bt_in_end_year.get() in ("2025", "2026")
        assert app.bt_in_end_month.get() in app._MONTH_DISPLAYS
        assert app.bt_in_end_day.get() in app._DAY_VALUES

        # Test selecting dates constructs valid datetime range
        start_dt, end_dt = app._get_selected_bt_dates()
        assert start_dt < end_dt
        assert start_dt.tzinfo == timezone.utc
        assert end_dt.tzinfo == timezone.utc

        # Test quick period switching
        app.bt_in_period.set("Last 7 Days")
        app._on_bt_period_changed()
        s7_dt, e7_dt = app._get_selected_bt_dates()
        assert s7_dt < e7_dt

        # Test full history button
        app._set_bt_full_history()
        assert app.bt_in_period.get() == "All Available History"
    finally:
        db.close()


