"""SQLite schema for QuantDeck.

Phase-1 tables:

``market_symbols``  one row per broker symbol QuantDeck knows about
``candles``         historical OHLCV, unique per (symbol, timeframe, timestamp)
``market_ticks``    real-time tick snapshots (see the note below)
``data_sync_runs``  audit trail for every synchronization attempt
``schema_info``     key/value metadata, including the schema version

Phase-2 table:

``signals``         the signal journal: one immutable row per generated signal,
                    including the exact indicator values and context that
                    produced it (see the immutability note below)

Indexing note
-------------
The ``UNIQUE (symbol, timeframe, timestamp)`` constraint on ``candles`` is
backed by a B-tree index on exactly that column tuple in that order, which is
also the index used by "latest candle", "candles in range" and "count per
symbol/timeframe" queries. Creating a second, identical non-unique index would
double the write cost for no read benefit, so the unique index is left to serve
both purposes.

Signal immutability note
------------------------
``signals`` has ``UNIQUE (symbol, timeframe, strategy_name, candle_timestamp)``.
That single constraint enforces three requirements at once: duplicate prevention,
no signal spam when a scan or watch loop runs repeatedly, and immutability - a row
is never updated, so a stored signal cannot change because newer candles arrived.
The row deliberately duplicates its indicator values instead of storing a pointer
to ``candles``, because a Phase-3 backtest must be able to replay exactly what was
known at signal time even after the candle history is extended.

Tick storage note
-----------------
Phase 1 only needs to prove that real-time data can be retrieved, so
``market_ticks`` stores *snapshots* with ``UNIQUE (symbol, time_msc)`` rather
than an unbounded tick stream: re-fetching an unchanged tick is a no-op instead
of a duplicate row. Retention is bounded by
:meth:`app.database.repositories.TickRepository.prune`. A high-frequency tick
store is out of scope.

Migration note
--------------
Schema 1 -> 2 is **purely additive**: it creates ``signals`` and its indexes. No
existing table or column changes, and no stored data is rewritten, which is why
``create_schema`` remains safe to run against a populated database.
"""

from __future__ import annotations

from app.database.connection import Database
from app.logging_config import get_logger
from app.signals.models import SIGNAL_STATUSES, SIGNAL_TYPES
from app.timeframes import TIMEFRAMES

logger = get_logger(__name__)

#: Bumped whenever the DDL below changes in a way that needs a migration.
#: 2 adds the ``signals`` table (Phase 2).
#: 3 adds ``backtest_runs``, ``backtest_trades`` and ``backtest_equity`` (Phase 3).
#: 4 adds Phase 4 adaptive learning, signal memory and model lifecycle tables.
SCHEMA_VERSION = 4
#: ``CHECK`` list generated from the single source of truth for timeframes, so
#: the database constraint can never drift from the Python constants.
_TIMEFRAME_CHECK = ", ".join(f"'{name}'" for name in TIMEFRAMES)

#: ``CHECK`` lists for signal types and statuses, generated the same way.
_SIGNAL_TYPE_CHECK = ", ".join(f"'{name}'" for name in SIGNAL_TYPES)
_SIGNAL_STATUS_CHECK = ", ".join(f"'{name}'" for name in SIGNAL_STATUSES)

#: Phase-3 lifecycle states (requirement 83) and trade results (requirement 68).
BACKTEST_STATUSES: tuple[str, ...] = ("RUNNING", "COMPLETED", "FAILED", "CANCELLED")
TRADE_RESULTS: tuple[str, ...] = ("WIN", "LOSS", "BREAKEVEN", "OPEN_AT_END", "SKIPPED")
_BACKTEST_STATUS_CHECK = ", ".join(f"'{name}'" for name in BACKTEST_STATUSES)
_TRADE_RESULT_CHECK = ", ".join(f"'{name}'" for name in TRADE_RESULTS)

#: Phase-4 learning states
OUTCOME_STATUSES: tuple[str, ...] = (
    "PENDING",
    "OPEN_FOR_EVALUATION",
    "WIN",
    "LOSS",
    "BREAK_EVEN",
    "EXPIRED",
    "INVALID_DATA",
)
MODEL_STATUSES: tuple[str, ...] = ("CANDIDATE", "VALIDATED", "ACTIVE", "REJECTED", "RETIRED")
DRIFT_STATUSES: tuple[str, ...] = ("NORMAL", "WARNING", "DRIFT_DETECTED", "INSUFFICIENT_DATA")
_OUTCOME_STATUS_CHECK = ", ".join(f"'{name}'" for name in OUTCOME_STATUSES)
_MODEL_STATUS_CHECK = ", ".join(f"'{name}'" for name in MODEL_STATUSES)
_DRIFT_STATUS_CHECK = ", ".join(f"'{name}'" for name in DRIFT_STATUSES)

MARKET_SYMBOLS_DDL = f"""
CREATE TABLE IF NOT EXISTS market_symbols (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol            TEXT    NOT NULL UNIQUE,
    description       TEXT,
    base_currency     TEXT,
    quote_currency    TEXT,
    currency_base     TEXT,
    currency_profit   TEXT,
    digits            INTEGER,
    point             REAL,
    trade_tick_size   REAL,
    trade_tick_value  REAL,
    volume_min        REAL,
    volume_max        REAL,
    volume_step       REAL,
    is_visible        INTEGER NOT NULL DEFAULT 0,
    is_selected       INTEGER NOT NULL DEFAULT 0,
    last_updated_at   TEXT    NOT NULL
);
"""

CANDLES_DDL = f"""
CREATE TABLE IF NOT EXISTS candles (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol       TEXT    NOT NULL,
    timeframe    TEXT    NOT NULL,
    timestamp    TEXT    NOT NULL,
    open         REAL    NOT NULL,
    high         REAL    NOT NULL,
    low          REAL    NOT NULL,
    close        REAL    NOT NULL,
    tick_volume  INTEGER NOT NULL DEFAULT 0,
    spread       INTEGER NOT NULL DEFAULT 0,
    real_volume  INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT    NOT NULL,
    CONSTRAINT uq_candles_symbol_timeframe_timestamp
        UNIQUE (symbol, timeframe, timestamp),
    CONSTRAINT ck_candles_timeframe
        CHECK (timeframe IN ({_TIMEFRAME_CHECK})),
    CONSTRAINT ck_candles_prices_positive
        CHECK (open > 0 AND high > 0 AND low > 0 AND close > 0),
    CONSTRAINT ck_candles_high_is_highest
        CHECK (high >= low AND high >= open AND high >= close),
    CONSTRAINT ck_candles_low_is_lowest
        CHECK (low <= open AND low <= close)
);
"""

MARKET_TICKS_DDL = """
CREATE TABLE IF NOT EXISTS market_ticks (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol       TEXT    NOT NULL,
    timestamp    TEXT,
    bid          REAL,
    ask          REAL,
    last         REAL,
    volume       INTEGER,
    time_msc     INTEGER,
    flags        INTEGER,
    volume_real  REAL,
    received_at  TEXT    NOT NULL,
    CONSTRAINT uq_market_ticks_symbol_time_msc
        UNIQUE (symbol, time_msc)
);
"""

DATA_SYNC_RUNS_DDL = """
CREATE TABLE IF NOT EXISTS data_sync_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol          TEXT    NOT NULL,
    timeframe       TEXT    NOT NULL,
    requested_from  TEXT,
    requested_to    TEXT,
    rows_received   INTEGER NOT NULL DEFAULT 0,
    rows_inserted   INTEGER NOT NULL DEFAULT 0,
    rows_updated    INTEGER NOT NULL DEFAULT 0,
    status          TEXT    NOT NULL,
    error_message   TEXT,
    started_at      TEXT    NOT NULL,
    completed_at    TEXT
);
"""

SCHEMA_INFO_DDL = """
CREATE TABLE IF NOT EXISTS schema_info (
    key    TEXT PRIMARY KEY,
    value  TEXT NOT NULL
);
"""

#: The Phase-2 signal journal. See the module docstring for the immutability and
#: duplicate-prevention reasoning behind its UNIQUE constraint.
#:
#: IMPORTANT - ``reference_entry_price`` / ``stop_loss`` / ``take_profit`` /
#: ``risk_reward_ratio`` are populated on ``WAIT`` rows too, recording the plan
#: that was assessed and REJECTED. They are therefore NOT a trade record:
#: ``signal_type`` is the only field that says whether a signal may be acted on
#: (``BUY``/``SELL``), and any consumer that treats a non-NULL stop loss as "a
#: trade happened" will act on refused signals. Filter on ``signal_type``.
SIGNALS_DDL = f"""
CREATE TABLE IF NOT EXISTS signals (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid                   TEXT    NOT NULL UNIQUE,

    symbol                 TEXT    NOT NULL,
    timeframe              TEXT    NOT NULL,

    strategy_name          TEXT    NOT NULL,
    strategy_version       TEXT    NOT NULL,

    signal_type            TEXT    NOT NULL,
    signal_score           INTEGER NOT NULL,

    candle_timestamp       TEXT    NOT NULL,
    generated_at           TEXT    NOT NULL,

    reference_entry_price  REAL,
    stop_loss              REAL,
    take_profit            REAL,
    risk_reward_ratio      REAL,

    atr                    REAL,

    rsi                    REAL,
    macd                   REAL,
    macd_signal            REAL,
    macd_histogram         REAL,
    adx                    REAL,

    ema20                  REAL,
    ema50                  REAL,
    ema200                 REAL,

    h4_trend               TEXT,
    h1_trend               TEXT,
    m15_trend              TEXT,

    market_structure       TEXT,

    nearest_support        REAL,
    nearest_resistance     REAL,

    spread                 REAL,

    explanation            TEXT    NOT NULL,
    context_json           TEXT    NOT NULL,

    status                 TEXT    NOT NULL DEFAULT 'GENERATED',

    CONSTRAINT uq_signals_identity
        UNIQUE (symbol, timeframe, strategy_name, candle_timestamp),
    CONSTRAINT ck_signals_type
        CHECK (signal_type IN ({_SIGNAL_TYPE_CHECK})),
    CONSTRAINT ck_signals_score
        CHECK (signal_score BETWEEN 0 AND 100),
    CONSTRAINT ck_signals_status
        CHECK (status IN ({_SIGNAL_STATUS_CHECK})),
    CONSTRAINT ck_signals_timeframe
        CHECK (timeframe IN ({_TIMEFRAME_CHECK}))
);
"""

#: Phase-3 run header (requirement 37). One row per `backtest` invocation, never
#: updated except to move through its lifecycle, so a completed run stays a
#: historical record (requirement 82).
#:
#: The headline metrics are **denormalised into this row on purpose**. A report is
#: then a single read that cannot disagree with the trades that produced it, and a
#: run cannot silently change meaning if a trade row is ever lost.
BACKTEST_RUNS_DDL = f"""
CREATE TABLE IF NOT EXISTS backtest_runs (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid                     TEXT    NOT NULL UNIQUE,

    symbol                   TEXT    NOT NULL,
    timeframe                TEXT    NOT NULL,
    strategy_name            TEXT    NOT NULL,
    strategy_version         TEXT    NOT NULL,

    start_date               TEXT    NOT NULL,
    end_date                 TEXT    NOT NULL,

    initial_balance          REAL    NOT NULL,
    lot_size                 REAL    NOT NULL,
    commission_per_lot       REAL    NOT NULL DEFAULT 0,
    slippage_points          REAL    NOT NULL DEFAULT 0,
    spread_model             TEXT    NOT NULL,
    swap_model               TEXT    NOT NULL,

    config_hash              TEXT    NOT NULL,
    dataset_hash             TEXT,
    dataset_candles          INTEGER NOT NULL DEFAULT 0,

    decisions                INTEGER NOT NULL DEFAULT 0,
    buy_signals              INTEGER NOT NULL DEFAULT 0,
    sell_signals             INTEGER NOT NULL DEFAULT 0,
    wait_signals             INTEGER NOT NULL DEFAULT 0,
    trades_opened            INTEGER NOT NULL DEFAULT 0,
    trades_closed            INTEGER NOT NULL DEFAULT 0,
    trades_open_at_end       INTEGER NOT NULL DEFAULT 0,
    skipped_signals          INTEGER NOT NULL DEFAULT 0,

    net_profit               REAL,
    profit_factor            REAL,
    profit_factor_undefined  INTEGER NOT NULL DEFAULT 0,
    expectancy               REAL,
    expectancy_r             REAL,
    win_rate                 REAL,
    max_drawdown             REAL,
    max_drawdown_percentage  REAL,
    longest_winning_streak   INTEGER NOT NULL DEFAULT 0,
    longest_losing_streak    INTEGER NOT NULL DEFAULT 0,
    unrealized_pnl           REAL NOT NULL DEFAULT 0,
    final_balance            REAL,
    peak_equity              REAL,

    notes                    TEXT    NOT NULL DEFAULT '[]',
    disclosures              TEXT    NOT NULL DEFAULT '[]',
    wait_reasons             TEXT    NOT NULL DEFAULT '{{}}',

    status                   TEXT    NOT NULL DEFAULT 'RUNNING',
    error_message            TEXT,
    created_at               TEXT    NOT NULL,
    completed_at             TEXT,
    replay_seconds           REAL,

    CONSTRAINT ck_backtest_runs_status
        CHECK (status IN ({_BACKTEST_STATUS_CHECK})),
    CONSTRAINT ck_backtest_runs_timeframe
        CHECK (timeframe IN ({_TIMEFRAME_CHECK})),
    CONSTRAINT ck_backtest_runs_balance
        CHECK (initial_balance > 0),
    CONSTRAINT ck_backtest_runs_lots
        CHECK (lot_size > 0),
    CONSTRAINT ck_backtest_runs_period
        CHECK (end_date > start_date)
);
"""

#: Phase-3 trade records (requirement 38). Immutable once a run completes, and
#: ``context_json`` carries the Phase-2 snapshot so a trade can still be explained
#: years later without depending on the current state of the ``signals`` table
#: (requirement 39).
BACKTEST_TRADES_DDL = f"""
CREATE TABLE IF NOT EXISTS backtest_trades (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid                  TEXT    NOT NULL UNIQUE,
    backtest_run_id       INTEGER NOT NULL,

    symbol                TEXT    NOT NULL,
    timeframe             TEXT    NOT NULL,
    strategy_name         TEXT    NOT NULL,
    strategy_version      TEXT    NOT NULL,

    signal_timestamp      TEXT    NOT NULL,
    entry_timestamp       TEXT    NOT NULL,
    exit_timestamp        TEXT,

    direction             TEXT    NOT NULL,

    reference_entry_price REAL,
    entry_price           REAL    NOT NULL,
    stop_loss             REAL    NOT NULL,
    take_profit           REAL    NOT NULL,
    exit_price            REAL,

    lot_size              REAL    NOT NULL,
    risk_distance         REAL    NOT NULL,
    reward_distance       REAL    NOT NULL,
    risk_reward           REAL,

    gross_pnl             REAL    NOT NULL DEFAULT 0,
    commission            REAL    NOT NULL DEFAULT 0,
    swap                  REAL    NOT NULL DEFAULT 0,
    slippage_cost         REAL    NOT NULL DEFAULT 0,
    spread_cost           REAL    NOT NULL DEFAULT 0,
    net_pnl               REAL    NOT NULL DEFAULT 0,

    result                TEXT    NOT NULL,
    state                 TEXT    NOT NULL,
    exit_reason           TEXT,
    r_multiple            REAL    NOT NULL DEFAULT 0,
    duration_seconds      REAL    NOT NULL DEFAULT 0,
    bars_held             INTEGER NOT NULL DEFAULT 0,
    gapped                INTEGER NOT NULL DEFAULT 0,
    signal_score          INTEGER,

    context_json          TEXT    NOT NULL DEFAULT '{{}}',

    FOREIGN KEY (backtest_run_id) REFERENCES backtest_runs (id) ON DELETE CASCADE,
    CONSTRAINT ck_backtest_trades_result
        CHECK (result IN ({_TRADE_RESULT_CHECK})),
    CONSTRAINT ck_backtest_trades_direction
        CHECK (direction IN ('BUY', 'SELL', 'LONG', 'SHORT')),
    CONSTRAINT ck_backtest_trades_timeframe
        CHECK (timeframe IN ({_TIMEFRAME_CHECK})),
    CONSTRAINT ck_backtest_trades_risk
        CHECK (risk_distance > 0)
);
"""

#: The equity timeline (requirement 36), stored rather than only reproducible.
#: One row per decision bar, so the drawdown a trader would actually have seen
#: while positions were live is recoverable from the database.
BACKTEST_EQUITY_DDL = """
CREATE TABLE IF NOT EXISTS backtest_equity (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    backtest_run_id      INTEGER NOT NULL,
    timestamp            TEXT    NOT NULL,
    balance              REAL    NOT NULL,
    equity               REAL    NOT NULL,
    open_pnl             REAL    NOT NULL DEFAULT 0,
    drawdown             REAL    NOT NULL DEFAULT 0,
    drawdown_percentage  REAL    NOT NULL DEFAULT 0,

    FOREIGN KEY (backtest_run_id) REFERENCES backtest_runs (id) ON DELETE CASCADE
);
"""

#: Phase-4 learning feature snapshots captured at signal decision time.
LEARNING_SIGNAL_FEATURES_DDL = """
CREATE TABLE IF NOT EXISTS learning_signal_features (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_uuid       TEXT    NOT NULL UNIQUE,
    symbol            TEXT    NOT NULL,
    timeframe         TEXT    NOT NULL,
    candle_timestamp  TEXT    NOT NULL,
    generated_at      TEXT    NOT NULL,
    direction         TEXT    NOT NULL,
    signal_score      INTEGER NOT NULL,
    regime            TEXT    NOT NULL,
    session           TEXT    NOT NULL,
    features_json     TEXT    NOT NULL,
    model_version     TEXT,
    created_at        TEXT    NOT NULL,

    FOREIGN KEY (signal_uuid) REFERENCES signals (uuid) ON DELETE CASCADE
);
"""

#: Phase-4 outcome tracking evaluated against subsequent market data.
LEARNING_OUTCOMES_DDL = f"""
CREATE TABLE IF NOT EXISTS learning_outcomes (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_uuid           TEXT    NOT NULL UNIQUE,
    status                TEXT    NOT NULL DEFAULT 'PENDING',
    entry_price           REAL,
    exit_price            REAL,
    exit_timestamp        TEXT,
    exit_reason           TEXT,
    horizon_bars          INTEGER NOT NULL DEFAULT 24,
    bars_held             INTEGER,
    gross_pnl             REAL,
    net_pnl               REAL,
    r_multiple            REAL,
    outcome_model_version TEXT    NOT NULL DEFAULT '1.0.0',
    evaluated_at          TEXT    NOT NULL,

    FOREIGN KEY (signal_uuid) REFERENCES signals (uuid) ON DELETE CASCADE,
    CONSTRAINT ck_learning_outcomes_status
        CHECK (status IN ({_OUTCOME_STATUS_CHECK}))
);
"""

#: Phase-4 candidate, validated, active and retired models registry.
LEARNING_MODELS_DDL = f"""
CREATE TABLE IF NOT EXISTS learning_models (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    model_uuid             TEXT    NOT NULL UNIQUE,
    model_version          TEXT    NOT NULL UNIQUE,
    status                 TEXT    NOT NULL DEFAULT 'CANDIDATE',
    training_start         TEXT    NOT NULL,
    training_end           TEXT    NOT NULL,
    training_samples       INTEGER NOT NULL,
    validation_samples     INTEGER NOT NULL,
    feature_schema_version TEXT    NOT NULL,
    target_definition      TEXT    NOT NULL,
    strategy_version       TEXT    NOT NULL,
    config_hash            TEXT    NOT NULL,
    metrics_json           TEXT    NOT NULL,
    artifact_path          TEXT    NOT NULL,
    rejection_reason       TEXT,
    promoted_at            TEXT,
    retired_at             TEXT,
    created_at             TEXT    NOT NULL,

    CONSTRAINT ck_learning_models_status
        CHECK (status IN ({_MODEL_STATUS_CHECK}))
);
"""

#: Phase-4 walk-forward and chronological validation fold results.
LEARNING_EVALUATIONS_DDL = """
CREATE TABLE IF NOT EXISTS learning_evaluations (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    model_uuid            TEXT    NOT NULL,
    fold_index            INTEGER NOT NULL,
    train_start           TEXT    NOT NULL,
    train_end             TEXT    NOT NULL,
    val_start             TEXT    NOT NULL,
    val_end               TEXT    NOT NULL,
    train_samples         INTEGER NOT NULL,
    val_samples           INTEGER NOT NULL,
    metrics_json          TEXT    NOT NULL,
    baseline_metrics_json TEXT    NOT NULL,
    passed                INTEGER NOT NULL DEFAULT 0,
    created_at            TEXT    NOT NULL,

    FOREIGN KEY (model_uuid) REFERENCES learning_models (model_uuid) ON DELETE CASCADE
);
"""

#: Phase-4 audit log for promotions, rollbacks, and lifecycle transitions.
LEARNING_AUDIT_LOG_DDL = """
CREATE TABLE IF NOT EXISTS learning_audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type  TEXT    NOT NULL,
    model_uuid  TEXT,
    details     TEXT    NOT NULL,
    created_at  TEXT    NOT NULL
);
"""

#: Phase-4 drift monitoring reports.
LEARNING_DRIFT_REPORTS_DDL = f"""
CREATE TABLE IF NOT EXISTS learning_drift_reports (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    report_uuid       TEXT    NOT NULL UNIQUE,
    status            TEXT    NOT NULL,
    window_samples    INTEGER NOT NULL,
    reference_samples INTEGER NOT NULL,
    metrics_json      TEXT    NOT NULL,
    summary           TEXT    NOT NULL,
    created_at        TEXT    NOT NULL,

    CONSTRAINT ck_learning_drift_status
        CHECK (status IN ({_DRIFT_STATUS_CHECK}))
);
"""


#: Secondary indexes. The candles unique index is intentionally not duplicated
#: here - see the module docstring.
INDEX_DDL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_candles_symbol_timeframe "
    "ON candles (symbol, timeframe);",
    "CREATE INDEX IF NOT EXISTS idx_market_ticks_symbol_timestamp "
    "ON market_ticks (symbol, timestamp DESC);",
    "CREATE INDEX IF NOT EXISTS idx_sync_runs_symbol_timeframe_started "
    "ON data_sync_runs (symbol, timeframe, started_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_sync_runs_status "
    "ON data_sync_runs (status);",
    # ``signals`` unique index covers (symbol, timeframe, strategy, candle).
    # These four serve the remaining read patterns: the journal for one symbol
    # newest-first, the global newest-first listing, and filtering by outcome
    # or lifecycle state.
    "CREATE INDEX IF NOT EXISTS idx_signals_symbol_candle "
    "ON signals (symbol, candle_timestamp DESC);",
    "CREATE INDEX IF NOT EXISTS idx_signals_generated_at "
    "ON signals (generated_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_signals_type "
    "ON signals (signal_type);",
    "CREATE INDEX IF NOT EXISTS idx_signals_status "
    "ON signals (status);",
    "CREATE INDEX IF NOT EXISTS idx_backtest_runs_uuid "
    "ON backtest_runs (uuid);",
    "CREATE INDEX IF NOT EXISTS idx_backtest_runs_symbol_created "
    "ON backtest_runs (symbol, timeframe, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_backtest_runs_config "
    "ON backtest_runs (config_hash);",
    "CREATE INDEX IF NOT EXISTS idx_backtest_trades_run "
    "ON backtest_trades (backtest_run_id, entry_timestamp);",
    "CREATE INDEX IF NOT EXISTS idx_backtest_trades_symbol "
    "ON backtest_trades (symbol, entry_timestamp DESC);",
    "CREATE INDEX IF NOT EXISTS idx_backtest_trades_result "
    "ON backtest_trades (result);",
    "CREATE INDEX IF NOT EXISTS idx_backtest_equity_run "
    "ON backtest_equity (backtest_run_id, timestamp);",
    "CREATE INDEX IF NOT EXISTS idx_learning_features_symbol_candle "
    "ON learning_signal_features (symbol, candle_timestamp DESC);",
    "CREATE INDEX IF NOT EXISTS idx_learning_features_regime "
    "ON learning_signal_features (regime);",
    "CREATE INDEX IF NOT EXISTS idx_learning_outcomes_status "
    "ON learning_outcomes (status);",
    "CREATE INDEX IF NOT EXISTS idx_learning_models_status "
    "ON learning_models (status);",
    "CREATE INDEX IF NOT EXISTS idx_learning_evaluations_model "
    "ON learning_evaluations (model_uuid);",
    "CREATE INDEX IF NOT EXISTS idx_learning_audit_type "
    "ON learning_audit_log (event_type, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_learning_drift_status "
    "ON learning_drift_reports (status, created_at DESC);",
)

ALL_TABLES: tuple[str, ...] = (
    "market_symbols",
    "candles",
    "market_ticks",
    "data_sync_runs",
    "signals",
    "backtest_runs",
    "backtest_trades",
    "backtest_equity",
    "learning_signal_features",
    "learning_outcomes",
    "learning_models",
    "learning_evaluations",
    "learning_audit_log",
    "learning_drift_reports",
    "schema_info",
)


def schema_statements() -> list[str]:
    """Return every DDL statement needed to create the schema, in order."""
    statements = [
        SCHEMA_INFO_DDL,
        MARKET_SYMBOLS_DDL,
        CANDLES_DDL,
        MARKET_TICKS_DDL,
        DATA_SYNC_RUNS_DDL,
        SIGNALS_DDL,
        BACKTEST_RUNS_DDL,
        BACKTEST_TRADES_DDL,
        BACKTEST_EQUITY_DDL,
        LEARNING_SIGNAL_FEATURES_DDL,
        LEARNING_OUTCOMES_DDL,
        LEARNING_MODELS_DDL,
        LEARNING_EVALUATIONS_DDL,
        LEARNING_AUDIT_LOG_DDL,
        LEARNING_DRIFT_REPORTS_DDL,
        *INDEX_DDL,
    ]
    return [statement.strip() for statement in statements]


def create_schema(db: Database) -> None:
    """Create every table and index if it does not already exist.

    Idempotent: running it against an existing database is a no-op, which is
    what makes ``python main.py`` safe to run repeatedly.
    """
    connection = db.connect()
    try:
        with db.transaction():
            for statement in schema_statements():
                connection.execute(statement)
            connection.execute(
                "INSERT INTO schema_info (key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(SCHEMA_VERSION),),
            )
            connection.execute(
                "INSERT INTO schema_info (key, value) VALUES ('created_at', datetime('now')) "
                "ON CONFLICT(key) DO NOTHING"
            )
    except Exception as exc:  # re-raised as DatabaseError by execute/transaction
        logger.error("Schema creation failed: %s", exc)
        raise
    logger.debug("Schema ready (version %d).", SCHEMA_VERSION)


def get_schema_version(db: Database) -> int | None:
    """Read the stored schema version, or ``None`` when not present."""
    row = db.query_one("SELECT value FROM schema_info WHERE key = 'schema_version'")
    if row is None:
        return None
    try:
        return int(row["value"])
    except (TypeError, ValueError):  # pragma: no cover - corrupt database
        return None


def set_metadata(db: Database, key: str, value: str) -> None:
    """Store a provenance value in ``schema_info`` (insert or replace).

    Used to record how the stored timestamps were derived - notably the measured
    MT5 terminal-clock offset - so a later phase can audit the data's history
    rather than having to trust it.
    """
    with db.transaction():
        db.execute(
            "INSERT INTO schema_info (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )


def get_metadata(db: Database, key: str) -> str | None:
    """Read a provenance value from ``schema_info``, or ``None``."""
    row = db.query_one("SELECT value FROM schema_info WHERE key = ?", (key,))
    return None if row is None else str(row["value"])


__all__ = [
    "ALL_TABLES",
    "CANDLES_DDL",
    "DATA_SYNC_RUNS_DDL",
    "MARKET_SYMBOLS_DDL",
    "MARKET_TICKS_DDL",
    "SCHEMA_VERSION",
    "SIGNALS_DDL",
    "create_schema",
    "get_metadata",
    "get_schema_version",
    "schema_statements",
    "set_metadata",
]
