"""Signal orchestration: load data, build context, decide, persist.

Phase-2 requirements 34-39 and 52.

This is the only Phase-2 module that touches both the database and the strategy,
which keeps every layer below it free of infrastructure. The steps are the ones
requirement 34 lists:

1. load the required market data (closed candles only);
2. calculate the indicators;
3. analyse the higher timeframes as they stood at signal time;
4. run Trend Pullback V1;
5. score it;
6. derive the reference entry;
7. derive stop and target;
8. validate R:R and level room;
9. produce BUY/SELL/WAIT;
10. store the signal (subject to the WAIT storage policy below);
11. return everything needed to print the explanation.

WAIT storage policy
-------------------
Actionable signals are always stored. ``WAIT`` decisions are stored only when
``STORE_WAIT_SIGNALS`` is enabled, and the default is **off**. The reason is
storage arithmetic rather than philosophy: a watch loop produces one decision per
closed M15 candle, so 4 symbols would add roughly 384 rows and a few hundred KB of
JSON per day (~140k rows/year) of rows that are almost all refusals. The
explanation is still printed in full, so nothing is hidden - it simply is not
archived by default. Phase 3 can enable it when a study needs the full series.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Sequence

from app.analysis.candles import frame_from_candle_rows
from app.analysis.context import MarketContext, build_context
from app.config import Config
from app.database.repositories import Repositories, SignalSaveResult
from app.errors import QuantDeckError
from app.learning.models import LearnedAssessment
from app.logging_config import get_logger
from app.signals.explanation import snapshot_json
from app.signals.models import SIGNAL_WAIT, SignalDecision
from app.signals.settings import StrategySettings
from app.signals.strategy import TrendPullbackV1
from app.timeutils import ensure_utc, utc_now

logger = get_logger(__name__)

#: Fallback precision when a symbol has never been resolved against the broker.
DEFAULT_DIGITS = 5
DEFAULT_POINT = 0.00001


@dataclass(frozen=True, slots=True)
class SignalOutcome:
    """One symbol's result, whether it succeeded or not."""

    symbol: str
    decision: SignalDecision | None = None
    stored: bool = False
    created: bool = False
    row_id: int | None = None
    error: str | None = None
    learned_assessment: LearnedAssessment | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.decision is not None

    @property
    def signal_type(self) -> str:
        return "ERROR" if self.decision is None else self.decision.signal_type

    @property
    def score(self) -> int:
        return 0 if self.decision is None else self.decision.score


def bars_to_load(settings: StrategySettings) -> int:
    """How many candles to read per timeframe.

    ``min_bars_required`` covers the indicators. Swing detection additionally
    needs ``swing_lookback`` swings on each side of the last bar, and a swing
    needs up to ``swing_left + swing_right`` bars, so the extra margin is what
    lets structure and levels be found at all rather than loading a few hundred
    bars and discovering there are no levels in them.
    """
    swing_margin = settings.swing_lookback * (settings.swing_left + settings.swing_right + 2)
    return settings.min_bars_required() + swing_margin


class SignalService:
    """Generates, explains and journals signals for one configuration."""

    def __init__(
        self,
        config: Config,
        settings: StrategySettings,
        repos: Repositories,
    ) -> None:
        self.config = config
        self.settings = settings
        self.repos = repos
        self.strategy = TrendPullbackV1(settings=settings)

    # -- data --------------------------------------------------------------
    def load_frames(self, symbol: str, moment: datetime) -> dict[str, Any]:
        """Read the candle frames required for one symbol, as of *moment*.

        Only the newest ``bars_to_load`` candles **that had opened by moment** are
        read. Both halves matter:

        * the read is bounded by the moment, so re-analysing a past candle loads
          the same history it saw originally rather than the newest bars in the
          table - without this, replaying an old candle eventually fails or drifts;
        * it is bounded in size, so a signal over a 765k-row database costs the same
          as one over a small one.
        """
        needed = bars_to_load(self.settings)
        timeframes = (self.settings.signal_timeframe, *self.settings.context_timeframes)
        frames: dict[str, Any] = {}
        for timeframe in timeframes:
            rows = self.repos.candles.latest_candles(
                symbol, timeframe, limit=needed, as_of=moment
            )
            if rows:
                frames[timeframe] = frame_from_candle_rows(rows)
            else:
                logger.info("%s %s: no stored candles, timeframe excluded", symbol, timeframe)
        return frames

    def symbol_metadata(self, symbol: str) -> tuple[int, float]:
        """``(digits, point)`` for *symbol*, from the stored broker metadata."""
        row = self.repos.symbols.get(symbol)
        if row is None:
            logger.debug(
                "%s has no stored broker metadata; using defaults (digits=%d)",
                symbol,
                DEFAULT_DIGITS,
            )
            return DEFAULT_DIGITS, DEFAULT_POINT
        digits = DEFAULT_DIGITS if row["digits"] is None else int(row["digits"])
        point = DEFAULT_POINT if row["point"] is None else float(row["point"])
        return digits, point

    # -- analysis ----------------------------------------------------------
    def build_market_context(self, symbol: str, now: datetime | None = None) -> MarketContext:
        """Load the data and assemble the multi-timeframe context."""
        moment = ensure_utc(now) if now is not None else utc_now()
        logger.info(
            "Analysing %s %s at %s UTC (strategy %s %s)",
            symbol,
            self.settings.signal_timeframe,
            moment.strftime("%Y-%m-%d %H:%M:%S"),
            self.settings.strategy_name,
            self.settings.strategy_version,
        )

        frames = self.load_frames(symbol, moment)
        if not frames:
            raise QuantDeckError(
                f"No stored candles for {symbol}. Run 'python main.py sync-history --symbols {symbol}' first."
            )

        digits, point = self.symbol_metadata(symbol)
        context = build_context(
            symbol,
            frames,
            self.settings,
            moment,
            digits=digits,
            point=point,
            last_sync_completed_at=self.repos.sync_runs.last_successful_completion(
                symbol, self.settings.signal_timeframe
            ),
        )
        logger.info(
            "Data available for %s: %s",
            symbol,
            "; ".join(
                f"{analysis.timeframe}={analysis.bars} bars" for analysis in context.all_timeframes
            ),
        )
        if context.problems:
            for problem in context.problems:
                logger.warning("%s: %s", symbol, problem)
        return context

    def analyse(
        self,
        symbol: str,
        *,
        now: datetime | None = None,
        persist: bool = True,
    ) -> SignalOutcome:
        """Full pipeline for one symbol. Never raises for an expected failure."""
        upper = symbol.strip().upper()
        try:
            context = self.build_market_context(upper, now=now)
            decision = self.strategy.evaluate(context)
        except QuantDeckError as exc:
            logger.error("Signal generation for %s failed: %s", upper, exc)
            return SignalOutcome(symbol=upper, error=str(exc))

        should_store = persist and (
            decision.signal_type != SIGNAL_WAIT or self.settings.store_wait_signals
        )
        if not should_store:
            logger.info(
                "%s %s: %s not stored (WAIT signals are only stored when STORE_WAIT_SIGNALS is on)",
                upper,
                decision.timeframe,
                decision.signal_type,
            )
            return SignalOutcome(symbol=upper, decision=decision, stored=False)

        try:
            saved = self._persist(decision, context)
        except QuantDeckError as exc:
            logger.error("Storing the %s signal for %s failed: %s", decision.signal_type, upper, exc)
            return SignalOutcome(symbol=upper, decision=decision, error=str(exc))

        logger.info(
            "%s %s: signal %s stored as row %d (%s)",
            upper,
            decision.timeframe,
            decision.signal_type,
            saved.row_id,
            "new" if saved.created else "already present",
        )

        learned_assessment = None
        if self.config.learning.enabled and saved.uuid:
            try:
                from app.services.learning_service import LearningService
                learning_svc = LearningService(self.repos, self.config.learning)
                learned_assessment = learning_svc.record_and_assess_decision(decision, saved.uuid)
            except Exception as exc:
                logger.warning("Learning assessment failed for %s: %s", upper, exc)

        return SignalOutcome(
            symbol=upper,
            decision=decision,
            stored=True,
            created=saved.created,
            row_id=saved.row_id,
            learned_assessment=learned_assessment,
        )

    def _persist(self, decision: SignalDecision, context: MarketContext) -> SignalSaveResult:
        """Map a decision onto the ``signals`` row and save it."""
        entry = context.entry.snapshot
        plan = decision.plan
        return self.repos.signals.save(self._record(decision, context, entry, plan))

    def _record(
        self,
        decision: SignalDecision,
        context: MarketContext,
        entry: Any,
        plan: Any,
    ) -> Mapping[str, Any]:
        """Build the exact column mapping for one signal.

        The indicator columns come from the *entry* timeframe's snapshot, which is
        the candle the signal is attached to. The higher-timeframe trend columns
        follow the configured context order (see ``MarketContext``); the full,
        unambiguous mapping is preserved in ``context_json``.

        The plan columns are written whenever the *assessed candidate* produced a
        mathematically valid plan, including on ``WAIT`` rows - so a ``WAIT`` row
        can legitimately carry an entry, stop and target. That is deliberate: it
        records the plan that was considered and rejected, which is exactly the
        evidence a later study needs. It also means these columns are **not** a
        trade record. ``signal_type`` is the only field that says whether a signal
        could be acted on; consumers must filter on it rather than on
        ``stop_loss IS NOT NULL``. See the note on ``SIGNALS_DDL``.
        """
        return {
            "symbol": decision.symbol,
            "timeframe": decision.timeframe,
            "strategy_name": decision.strategy_name,
            "strategy_version": decision.strategy_version,
            "signal_type": decision.signal_type,
            "signal_score": int(decision.score),
            "candle_timestamp": decision.candle_timestamp,
            "generated_at": decision.generated_at,
            "reference_entry_price": None if plan is None else plan.reference_entry,
            "stop_loss": None if plan is None or not plan.valid else plan.stop_loss,
            "take_profit": None if plan is None or not plan.valid else plan.take_profit,
            "risk_reward_ratio": None if plan is None else plan.risk_reward,
            "atr": entry.atr,
            "rsi": entry.rsi,
            "macd": entry.macd,
            "macd_signal": entry.macd_signal,
            "macd_histogram": entry.macd_histogram,
            "adx": entry.adx,
            "ema20": entry.ema_fast,
            "ema50": entry.ema_slow,
            "ema200": entry.ema_long,
            "h4_trend": context.higher_trend,
            "h1_trend": context.intermediate_trend,
            "m15_trend": context.entry_trend,
            "market_structure": context.entry.structure.label,
            "nearest_support": context.entry.levels.support,
            "nearest_resistance": context.entry.levels.resistance,
            "spread": context.spread_points,
            "explanation": decision.explanation_text(),
            "context_json": snapshot_json(decision.context_snapshot),
        }

    # -- scan --------------------------------------------------------------
    def scan(
        self,
        symbols: Sequence[str],
        *,
        now: datetime | None = None,
        persist: bool = True,
    ) -> list[SignalOutcome]:
        """Analyse several symbols, isolating failures.

        One symbol with missing or broken data must not abort the scan - the user
        needs to see the other results plus the reason this one failed.
        """
        moment = ensure_utc(now) if now is not None else utc_now()
        outcomes: list[SignalOutcome] = []
        logger.info("Market scan started for %d symbol(s)", len(symbols))
        for symbol in symbols:
            outcomes.append(self.analyse(symbol, now=moment, persist=persist))
        logger.info("Market scan finished (%d symbol(s))", len(outcomes))
        return outcomes

    # -- history -----------------------------------------------------------
    def history(
        self, *, limit: int = 20, symbol: str | None = None
    ) -> list[Any]:
        """Stored signals, newest first."""
        return self.repos.signals.recent(limit=limit, symbol=symbol)


__all__ = [
    "DEFAULT_DIGITS",
    "DEFAULT_POINT",
    "SignalOutcome",
    "SignalService",
    "bars_to_load",
]
