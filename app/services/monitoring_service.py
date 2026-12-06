"""Live market-data monitoring loop and operational coordinator (Phase 5, Sections 3, 5, 8, 9, 10).

Orchestrates long-running real-time candle monitoring across configured symbols and timeframes:
1. Enforces single-instance process lockfile protection.
2. Manages persistent MT5 connection with automatic backoff reconnection on disconnection.
3. Detects closed-candle boundaries; processes each closed bar at most once.
4. Generates Phase 2 deterministic signals + Phase 4 statistical learning assessments.
5. Persists signals and immutable feature snapshots (deduplicated by symbol, timeframe, strategy, candle timestamp).
6. Automatically resolves pending signal outcomes against newly arrived historical candles.
7. Dispatches local notifications and console alerts on actionable signals.
8. Handles graceful shutdown on SIGINT/SIGTERM, safely releasing locks and database connections.
"""

from __future__ import annotations

import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Sequence

from app.config import Config
from app.database.connection import Database
from app.database.repositories import Repositories
from app.errors import MT5ConnectionError, QuantDeckError
from app.logging_config import get_logger
from app.monitoring.lock import ProcessLock
from app.mt5.connection import MT5_AVAILABLE, MT5Connection
from app.mt5.market_data import MarketDataService
from app.mt5.symbols import SymbolService
from app.services.history_service import HistoryService
from app.services.learning_service import LearningService
from app.services.signal_service import SignalOutcome, SignalService
from app.analysis.candles import closed_candles, frame_from_candle_rows
from app.signals.models import SIGNAL_BUY, SIGNAL_SELL, SIGNAL_WAIT
from app.signals.settings import StrategySettings
from app.timeutils import format_utc, utc_now

logger = get_logger(__name__)


@dataclass
class MonitorStats:
    """Runtime telemetry and statistics for the monitoring session."""

    start_time: datetime = field(default_factory=utc_now)
    cycles_completed: int = 0
    closed_bars_detected: int = 0
    signals_generated: int = 0
    actionable_signals: int = 0
    outcomes_evaluated: int = 0
    mt5_reconnect_attempts: int = 0
    last_cycle_time: datetime | None = None
    last_error: str | None = None


class MonitoringService:
    """Enterprise-grade multi-instrument live market monitoring engine."""

    def __init__(
        self,
        config: Config,
        db: Database,
        repos: Repositories,
        *,
        poll_interval_sec: float = 10.0,
        enable_sound: bool = True,
        on_signal_callback: Callable[[SignalOutcome], None] | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.repos = repos
        self.poll_interval_sec = max(2.0, float(poll_interval_sec))
        self.enable_sound = enable_sound
        self.on_signal_callback = on_signal_callback

        self.stats = MonitorStats()
        self._stop_requested = False
        self._lock_path = self.config.database_path.parent / "quantdeck.lock"

        # Signal service
        self.signal_settings = config.signal
        self.signal_service = SignalService(config, self.signal_settings, repos)
        self.learning_service = LearningService(repos, config.learning)

        # Processed candle memory: (symbol, timeframe) -> last_closed_timestamp
        self._decided_candles: dict[tuple[str, str], datetime] = {}

    def request_stop(self) -> None:
        """Signal the monitor loop to perform a graceful shutdown."""
        self._stop_requested = True
        logger.info("Graceful shutdown requested for monitoring loop.")

    def run(
        self,
        *,
        symbols: Sequence[str] | None = None,
        max_iterations: int | None = None,
        sync_mt5: bool = True,
    ) -> MonitorStats:
        """Execute the live monitoring loop with lockfile protection and signal traps."""
        active_symbols = list(symbols or self.config.symbols)
        lock = ProcessLock(self._lock_path)

        with lock:
            self._setup_signal_handlers()
            self._seed_processed_memory(active_symbols)

            logger.info(
                "Starting QuantDeck monitor loop on %d symbols: %s (timeframe=%s, interval=%.1fs)",
                len(active_symbols),
                ", ".join(active_symbols),
                self.signal_settings.signal_timeframe,
                self.poll_interval_sec,
            )

            connection: MT5Connection | None = None
            if sync_mt5 and MT5_AVAILABLE:
                connection = MT5Connection(self.config)
                self._safe_connect_mt5(connection)

            try:
                iteration = 0
                while not self._stop_requested:
                    iteration += 1
                    self.stats.cycles_completed = iteration
                    self.stats.last_cycle_time = utc_now()

                    # 1. MT5 Sync & Reconnect Check
                    if sync_mt5 and connection is not None:
                        self._sync_active_candles(connection, active_symbols)

                    # 2. Check Closed Candle Boundaries
                    newly_closed = self._process_closed_candles(active_symbols)

                    # 3. Update Pending Outcomes on New Candles
                    if newly_closed > 0:
                        try:
                            counts = self.learning_service.update_outcomes()
                            self.stats.outcomes_evaluated += counts.get("evaluated", 0)
                        except Exception as exc:
                            logger.warning("Automated outcome update error: %s", exc)

                    if max_iterations is not None and iteration >= max_iterations:
                        logger.info("Reached maximum iterations (%d). Stopping loop.", max_iterations)
                        break

                    # Responsive sleep
                    self._sleep_responsive(self.poll_interval_sec)

            finally:
                if connection is not None:
                    try:
                        connection.shutdown()
                    except Exception as exc:
                        logger.debug("MT5 connection shutdown error: %s", exc)

                logger.info(
                    "Monitoring loop stopped. Cycles: %d, Signals: %d (Actionable: %d), Outcomes: %d",
                    self.stats.cycles_completed,
                    self.stats.signals_generated,
                    self.stats.actionable_signals,
                    self.stats.outcomes_evaluated,
                )

        return self.stats

    # -----------------------------------------------------------------------
    # Setup & Memory Seeding
    # -----------------------------------------------------------------------
    def _setup_signal_handlers(self) -> None:
        """Register graceful shutdown handlers for SIGINT and SIGTERM."""
        def _handler(signum: int, frame: Any) -> None:
            sig_name = "SIGINT" if signum == signal.SIGINT else "SIGTERM"
            logger.info("Received termination signal %s. Shutting down gracefully...", sig_name)
            self._stop_requested = True

        try:
            signal.signal(signal.SIGINT, _handler)
            signal.signal(signal.SIGTERM, _handler)
        except (ValueError, AttributeError):
            pass

    def _seed_processed_memory(self, symbols: Sequence[str]) -> None:
        """Seed processed candle timestamps from SQLite journal to prevent duplicates on restart."""
        tf = self.signal_settings.signal_timeframe
        strat = self.signal_settings.strategy_name

        for sym in symbols:
            stored_ts = self.repos.signals.latest_candle_timestamp(sym, tf, strat)
            if stored_ts is not None:
                self._decided_candles[(sym, tf)] = stored_ts
                logger.debug("%s %s: seeded last processed candle as %s", sym, tf, stored_ts)

    # -----------------------------------------------------------------------
    # MT5 Connection & Sync
    # -----------------------------------------------------------------------
    def _safe_connect_mt5(self, connection: MT5Connection) -> bool:
        """Connect to MT5 with bounded exponential backoff."""
        backoffs = [2.0, 5.0, 10.0, 20.0, 30.0]
        for delay in backoffs:
            if self._stop_requested:
                return False
            try:
                connection.initialize()
                logger.info("MT5 connection initialized successfully.")
                return True
            except Exception as exc:
                self.stats.mt5_reconnect_attempts += 1
                self.stats.last_error = str(exc)
                logger.warning("MT5 connection attempt failed: %s. Retrying in %.1fs...", exc, delay)
                time.sleep(delay)
        return False

    def _sync_active_candles(self, connection: MT5Connection, symbols: Sequence[str]) -> None:
        """Incremental refresh of latest candles from MT5."""
        try:
            market = MarketDataService(connection, self.config)
            service = HistoryService(self.config, SymbolService(connection), market, self.repos)
            tfs = [self.signal_settings.signal_timeframe, *self.signal_settings.context_timeframes]
            service.sync_all(symbols=list(symbols), timeframes=tfs)
        except Exception as exc:
            self.stats.last_error = str(exc)
            logger.warning("Incremental MT5 candle sync failed: %s; using stored history", exc)
            # Verify if connection is still alive
            if not connection.is_connected:
                logger.warning("MT5 terminal disconnected. Attempting reconnection...")
                self._safe_connect_mt5(connection)

    # -----------------------------------------------------------------------
    # Closed Candle Processing & Signal Generation
    # -----------------------------------------------------------------------
    def _process_closed_candles(self, symbols: Sequence[str]) -> int:
        """Examine symbols for newly closed bars and generate signals."""
        now = utc_now()
        tf = self.signal_settings.signal_timeframe
        new_closed_count = 0

        for sym in symbols:
            if self._stop_requested:
                break

            rows = self.repos.candles.latest_candles(sym, tf, limit=5)
            if not rows:
                continue

            frame = frame_from_candle_rows(rows)
            closed = closed_candles(frame, tf, now)
            if closed.empty:
                continue

            latest_closed_ts = closed["timestamp"].iloc[-1].to_pydatetime()
            key = (sym, tf)

            # Deduplication: only process if timestamp is strictly newer
            if self._decided_candles.get(key) == latest_closed_ts:
                continue

            # Mark processed
            self._decided_candles[key] = latest_closed_ts
            self.stats.closed_bars_detected += 1
            new_closed_count += 1

            logger.info("[%s] %s %s: new closed candle detected at %s", format_utc(now), sym, tf, latest_closed_ts)

            # Generate Signal via SignalService (evaluates Phase 2 + Phase 4 assessment + persistence)
            outcome = self.signal_service.analyse(sym, now=now, persist=True)
            self.stats.signals_generated += 1

            if outcome.decision and outcome.decision.signal_type in (SIGNAL_BUY, SIGNAL_SELL):
                self.stats.actionable_signals += 1
                self._dispatch_actionable_alert(outcome)

            if self.on_signal_callback is not None:
                self.on_signal_callback(outcome)

        return new_closed_count

    def _dispatch_actionable_alert(self, outcome: SignalOutcome) -> None:
        """Trigger local alert notification on actionable BUY/SELL signals."""
        decision = outcome.decision
        if not decision:
            return

        banner = (
            f"\n{'*' * 74}\n"
            f"*** NEW ACTIONABLE SIGNAL: {decision.signal_type} {decision.symbol} {decision.timeframe} (Score: {decision.score}/100) ***\n"
            f"*** Entry: {decision.plan.reference_entry if decision.plan else '-'} | "
            f"SL: {decision.plan.stop_loss if decision.plan else '-'} | "
            f"TP: {decision.plan.take_profit if decision.plan else '-'} ***\n"
            f"{'*' * 74}\n"
        )
        print(banner)

        if self.enable_sound:
            try:
                if sys.platform == "win32":
                    import winsound
                    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
                else:
                    sys.stdout.write("\a")
                    sys.stdout.flush()
            except Exception:
                pass

    def _sleep_responsive(self, duration_sec: float) -> None:
        """Sleep in small 200ms increments to stay responsive to termination signals."""
        steps = int(duration_sec / 0.2)
        for _ in range(max(1, steps)):
            if self._stop_requested:
                break
            time.sleep(0.2)
