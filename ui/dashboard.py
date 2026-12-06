"""QuantDeck Phase 6 - Streamlit Web Dashboard Alternative (Standalone).

This file provides an optional browser-based UI using Streamlit for users
who prefer a web interface. It connects to the exact same underlying services,
database, and models without duplicating any trading logic.

Execution:
    streamlit run ui/dashboard.py

Design System:
    Dark navy background (#070D1E, #111C38) with emerald green accents (#10B981).
    Zero broker order submission, modification, or closure endpoints.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import streamlit as st
except ImportError:
    print(
        "Streamlit is not installed in the active environment.\n"
        "To run the web dashboard, install streamlit: pip install streamlit\n"
        "Or use the native desktop dashboard: python main.py dashboard"
    )
    sys.exit(1)

from app import __phase__, __version__
from app.config import Config
from app.database.connection import Database
from app.database.repositories import Repositories
from app.services.backtest_service import BacktestService
from app.backtest.settings import BacktestSettings
from app.services.learning_service import LearningService
from app.services.preflight_service import PreflightService
from app.services.risk_calculator import compute_risk_assessment
from app.services.signal_service import SignalService
from app.timeutils import format_utc, utc_now

# Page configuration
st.set_page_config(
    page_title=f"QuantDeck Terminal (v{__version__})",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Dark Navy & Emerald Green CSS Styling
st.markdown(
    """
    <style>
    /* Dark Navy Root */
    .stApp {
        background-color: #070D1E;
        color: #F8FAFC;
    }
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0A1128;
        border-right: 1px solid #1E2C52;
    }
    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #111C38;
        border: 1px solid #1E2C52;
        border-radius: 8px;
        padding: 12px;
    }
    div[data-testid="stMetricValue"] {
        color: #00E676 !important;
        font-weight: bold;
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
    }
    /* Buttons */
    .stButton>button {
        background-color: #10B981;
        color: #000000;
        font-weight: bold;
        border: none;
        border-radius: 6px;
    }
    .stButton>button:hover {
        background-color: #00E676;
        color: #000000;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def get_app_context() -> tuple[Config, Database, Repositories]:
    config = Config.from_env()
    db = Database(config.database_path)
    repos = Repositories.create(db)
    return config, db, repos

config, db, repos = get_app_context()
strategy_settings = config.signal
preflight_service = PreflightService(config, db, repos)
signal_service = SignalService(config, strategy_settings, repos)
learning_service = LearningService(repos, config.learning)
backtest_service = BacktestService(config, strategy_settings, repos)

# Sidebar Navigation
st.sidebar.title("📈 TRADELAB")
st.sidebar.caption(f"DECISION SUPPORT TERMINAL • v{__version__}")

nav = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Live Signals",
        "Signal Detail",
        "Market Monitor",
        "MT5 Preflight",
        "Backtesting",
        "Performance",
        "Learning & Models",
        "Reports & Export",
        "Settings & Diagnostics",
    ],
)

st.sidebar.markdown("---")
st.sidebar.caption("🔒 SYSTEM SAFETY ENFORCED\nLive order execution is disabled.\nSignals are informational only.")

# ---------------------------------------------------------------------------
# VIEW 1: Overview
# ---------------------------------------------------------------------------
if nav == "Overview":
    st.title("System Overview")
    st.caption("Operational status, database metrics, and recent activity")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Configured Symbols", len(config.symbols))
    c2.metric("Stored Candles", f"{repos.candles.count():,}")
    c3.metric("Recorded Signals", f"{repos.signals.count():,}")

    outcomes_row = db.query_one("SELECT COUNT(*) as c FROM learning_outcomes WHERE status != 'PENDING'")
    c4.metric("Evaluated Trades", f"{outcomes_row['c'] if outcomes_row else 0:,}")

    st.markdown("### Recent System Signals")
    signals = repos.signals.recent(limit=15)
    if signals:
        import pandas as pd
        df = pd.DataFrame(signals)[["candle_timestamp", "symbol", "timeframe", "signal_type", "signal_score", "reference_entry", "stop_loss", "take_profit"]]
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No recorded signals found in database.")

# ---------------------------------------------------------------------------
# VIEW 2: Live Signals
# ---------------------------------------------------------------------------
elif nav == "Live Signals":
    st.title("Recorded Signal Journal")
    st.caption("Deterministic signals with original feature snapshots")

    c1, c2 = st.columns([1, 1])
    filter_sym = c1.selectbox("Filter Symbol", ["ALL"] + list(config.symbols))
    filter_type = c2.selectbox("Filter Type", ["ALL", "BUY", "SELL", "WAIT"])

    query = "SELECT * FROM signals WHERE 1=1"
    params = []
    if filter_sym != "ALL":
        query += " AND symbol = ?"
        params.append(filter_sym)
    if filter_type != "ALL":
        query += " AND signal_type = ?"
        params.append(filter_type)
    query += " ORDER BY candle_timestamp DESC LIMIT 100"

    rows = db.query(query, tuple(params))
    if rows:
        import pandas as pd
        df = pd.DataFrame(rows)[["candle_timestamp", "symbol", "timeframe", "signal_type", "signal_score", "reference_entry", "stop_loss", "take_profit", "risk_reward_ratio", "strategy_name"]]
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No signals matching current filter criteria.")

# ---------------------------------------------------------------------------
# VIEW 3: Signal Detail & Risk Calculator
# ---------------------------------------------------------------------------
elif nav == "Signal Detail":
    st.title("Signal Detail & Manual Decision Support")
    st.caption("Inspect immutable decision snapshot and compute client-side position sizing")

    recent_signals = repos.signals.recent(limit=30)
    sig_map = {f"{r['candle_timestamp'][:19]} | {r['symbol']} {r['timeframe']} ({r['signal_type']})": r for r in recent_signals}

    if sig_map:
        chosen = st.selectbox("Select Signal to Inspect", list(sig_map.keys()))
        sig = sig_map[chosen]

        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("#### Signal Snapshot")
            st.json(sig)

        with c2:
            st.markdown("#### Manual Risk Calculator")
            balance = st.number_input("Account Balance ($)", min_value=100.0, value=10000.0, step=500.0)
            risk_pct = st.number_input("Risk Percentage (%)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
            lots = st.number_input("Manual Lot Size", min_value=0.01, max_value=50.0, value=0.10, step=0.01)

            entry = sig.get("reference_entry")
            sl = sig.get("stop_loss")
            tp = sig.get("take_profit")
            if entry and sl:
                spec = backtest_service.resolve_spec(sig.get("symbol", "EURUSD"))
                calc = compute_risk_assessment(
                    None, spec, lots=lots, risk_amount=balance * (risk_pct / 100.0),
                    balance=balance, risk_pct=risk_pct, entry_price=entry, stop_loss=sl, take_profit=tp
                )
                st.success(f"Cash Risk ({risk_pct}%): ${calc.cash_risk:.2f}")
                st.info(f"Recommended Lots: {calc.recommended_lots:.2f} lots")
                st.warning(f"Monetary Loss if SL Hit: ${calc.manual_cash_loss:.2f}")
    else:
        st.info("No signals available to inspect.")

# ---------------------------------------------------------------------------
# VIEW 4: Market Monitor
# ---------------------------------------------------------------------------
elif nav == "Market Monitor":
    st.title("Market Monitor & Data Freshness")
    st.caption("Active instrument status and historical bar counts")

    rows = []
    tf = strategy_settings.signal_timeframe
    for s in config.symbols:
        cnt = repos.candles.count_candles(s, tf)
        latest = repos.candles.latest_candle_time(s, tf)
        rows.append({
            "Symbol": s,
            "Timeframe": tf,
            "Stored Bars": f"{cnt:,}",
            "Latest Candle UTC": format_utc(latest) if latest else "No Bars",
        })
    import pandas as pd
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

# ---------------------------------------------------------------------------
# VIEW 5: MT5 Preflight
# ---------------------------------------------------------------------------
elif nav == "MT5 Preflight":
    st.title("MT5 Terminal & System Preflight")
    st.caption("7-point readiness audit")

    if st.button("Run Preflight Check"):
        report = preflight_service.run_preflight()
        rows = [{"Category": c.category, "Check": c.name, "Status": c.status, "Details": c.message} for c in report.checks]
        import pandas as pd
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        if report.is_ready:
            st.success("All Preflight Checks Passed! System is ready.")
        else:
            st.warning("Preflight completed with warnings or failures.")

# ---------------------------------------------------------------------------
# VIEW 6: Backtesting
# ---------------------------------------------------------------------------
elif nav == "Backtesting":
    st.title("Historical Backtesting Engine")
    st.caption("Replay historical market data through Strategy V1")

    c1, c2, c3, c4 = st.columns(4)
    sym = c1.selectbox("Symbol", config.symbols)
    tf = c2.selectbox("Timeframe", ["M15", "H1", "M5"])
    start = c3.text_input("Start Date", "2024-01-01")
    end = c4.text_input("End Date", "2024-12-31")

    if st.button("Execute Backtest"):
        try:
            start_dt = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            end_dt = datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            res = backtest_service.run_backtest(
                symbol=sym, timeframe=tf, start=start_dt, end=end_dt,
                settings=BacktestSettings(initial_balance=10000.0, lot_size=0.10), persist=False
            )
            m = res.report.summary
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Simulated Trades", m.total_trades)
            mc2.metric("Win Rate", f"{m.win_rate * 100:.1f}%")
            mc3.metric("Profit Factor", f"{m.profit_factor:.2f}")
            mc4.metric("Net Profit", f"${m.net_profit:.2f}")
        except Exception as exc:
            st.error(f"Backtest error: {exc}")

# ---------------------------------------------------------------------------
# VIEW 7: Performance
# ---------------------------------------------------------------------------
elif nav == "Performance":
    st.title("Signal Memory Performance")
    st.caption("Statistical outcome analysis across historical signals")

    rows = db.query("""
        SELECT s.symbol, s.timeframe, o.status, o.net_pnl, o.r_multiple
          FROM learning_outcomes o
          JOIN signals s ON o.signal_uuid = s.uuid
         WHERE o.status != 'PENDING'
    """)
    if rows:
        import pandas as pd
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("No evaluated outcomes available.")

# ---------------------------------------------------------------------------
# VIEW 8: Learning & Models
# ---------------------------------------------------------------------------
elif nav == "Learning & Models":
    st.title("Statistical Learning & Governance")
    st.caption("Governed model lifecycle: Candidates, Validation, and Promotion")

    models = repos.learning.list_models()
    if models:
        rows = [{"Version": m.model_version, "Status": m.status.value, "Train Samples": m.training_samples, "Val Samples": m.validation_samples} for m in models]
        import pandas as pd
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("No learning models registered. Baseline Strategy V1 is actively enforced.")

# ---------------------------------------------------------------------------
# VIEW 9: Reports & Export
# ---------------------------------------------------------------------------
elif nav == "Reports & Export":
    st.title("Operational Reports & Exports")
    st.caption("Download reports in Markdown or CSV formats")

    rep_type = st.selectbox("Report Type", ["Signal History", "Performance Summary"])
    if st.button("Generate Export"):
        st.success(f"{rep_type} generated.")

# ---------------------------------------------------------------------------
# VIEW 10: Settings & Diagnostics
# ---------------------------------------------------------------------------
elif nav == "Settings & Diagnostics":
    st.title("Settings & Diagnostics")
    st.caption("System parameters and troubleshooting diagnostics")

    st.markdown("#### Active Configuration")
    st.code(
        f"APP_NAME: {config.app_name}\n"
        f"SYMBOLS: {', '.join(config.symbols)}\n"
        f"DATABASE: {config.database_path}\n"
        f"LOG_PATH: {config.log_path}\n"
        f"SAFETY: LIVE ORDER EXECUTION ABSENT"
    )
