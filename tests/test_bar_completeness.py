"""Regression tests for the partial-bar (candle staleness) defect.

Found during the adversarial QA pass on real MetaQuotes-Demo data: a sync ran at
11:37 and stored the M15 bar that opened at 11:30. That bar does not close until
11:45, so the stored high/low/close were a snapshot of a bar that was still
forming. ``closed_candles`` only asks "has this bar's open time passed?", which
was true, so the partial bar was accepted as final and used for a signal.

Wall-clock reasoning cannot detect this: by the time the signal is requested the
bar *has* closed, it is the stored *values* that are stale. The sync audit trail
can detect it, because a sync that completed after the bar closed must have
fetched the finished bar. These tests pin that behaviour down.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.analysis.candles import candle_close_time
from app.analysis.context import build_context
from app.analysis.indicators import InsufficientDataError
from app.signals.settings import StrategySettings
from app.signals.strategy import TrendPullbackV1
from app.timeutils import to_db, utc_now

from tests.conftest import SCENARIO_LAST_M15, SCENARIO_NOW, scenario_frames

STRATEGY = TrendPullbackV1(settings=StrategySettings())


def context_with_sync(direction: int = 1, *, completed_at):
    """The standard favourable scenario, with a sync completion time attached."""
    return build_context(
        "EURUSD",
        scenario_frames(direction),
        StrategySettings(),
        SCENARIO_NOW,
        last_sync_completed_at=completed_at,
    )


class TestBarCompletenessDetection:
    """``entry_bar_is_final`` must be decidable from the sync completion time."""

    def test_bar_closes_at_expected_time(self) -> None:
        context = context_with_sync(1, completed_at=None)
        assert context.entry_bar_closed_at == candle_close_time(
            context.candle_timestamp, "M15"
        )
        assert context.entry_bar_closed_at == SCENARIO_LAST_M15 + timedelta(minutes=15)

    def test_sync_after_close_is_final(self) -> None:
        context = context_with_sync(1, completed_at=None)
        after = context.entry_bar_closed_at + timedelta(seconds=1)
        assert context_with_sync(1, completed_at=after).entry_bar_is_final is True

    def test_sync_exactly_at_close_is_final(self) -> None:
        # A sync completing exactly at the close time has fetched the finished bar.
        context = context_with_sync(1, completed_at=None)
        context = context_with_sync(1, completed_at=context.entry_bar_closed_at)
        assert context.entry_bar_is_final is True

    def test_sync_before_close_is_not_final(self) -> None:
        context = context_with_sync(1, completed_at=None)
        before = context.entry_bar_closed_at - timedelta(minutes=8)
        assert context_with_sync(1, completed_at=before).entry_bar_is_final is False

    def test_no_sync_record_is_unknown(self) -> None:
        assert context_with_sync(1, completed_at=None).entry_bar_is_final is None

    def test_utc_now_is_final_for_a_historical_bar(self) -> None:
        # The scenario bar is in the past, so a sync that just completed covers it.
        assert context_with_sync(1, completed_at=utc_now()).entry_bar_is_final is True


class TestBarCompletenessStrategyBehaviour:
    """A bar known to be partial is refused; unknown is warned about."""

    def _evaluate(self, completed_at):
        return STRATEGY.evaluate(context_with_sync(1, completed_at=completed_at))

    def _entry_check(self, decision):
        return next(c for c in decision.evaluation.checks if c.name == "entry_bar_is_final")

    def test_partial_bar_is_vetoed(self) -> None:
        context = context_with_sync(1, completed_at=None)
        stale = context.entry_bar_closed_at - timedelta(minutes=8)
        decision = self._evaluate(stale)

        check = self._entry_check(decision)
        assert check.ok is False
        assert check.hard is True
        assert "may be partial" in check.detail
        assert "sync-history" in check.detail
        assert decision.signal_type == "WAIT"
        # The score describes how completely the assessed direction met the
        # conditions; it is not zero just because the decision is WAIT. The
        # explanation names the blocking requirement.
        assert decision.score == 81
        assert any(
            "may be partial" in line for line in decision.explanation_lines
        ), "the refusal reason must reach the user-facing explanation"

    def test_fresh_bar_is_allowed(self) -> None:
        context = context_with_sync(1, completed_at=None)
        fresh = context.entry_bar_closed_at + timedelta(minutes=5)
        decision = self._evaluate(fresh)

        assert self._entry_check(decision).ok is True
        assert decision.signal_type == "BUY"

    def test_unknown_completeness_warns_without_vetoing(self) -> None:
        decision = self._evaluate(None)
        assert self._entry_check(decision).ok is True, "no evidence of a problem must not block"
        assert any(
            "completeness could not be confirmed" in w for w in decision.evaluation.warnings
        )
        assert decision.signal_type == "BUY", "warnings alone must not change the action"

    def test_veto_wins_over_otherwise_perfect_setup(self) -> None:
        # The scenario produces a maximal BUY when the bar is trusted, so a
        # refusal here cannot be an accident of some other check.
        trusted = context_with_sync(1, completed_at=utc_now())
        assert STRATEGY.evaluate(trusted).signal_type == "BUY"

        stale = trusted.entry_bar_closed_at - timedelta(minutes=1)
        assert self._evaluate(stale).signal_type == "WAIT"

    def test_the_veto_is_the_only_reason_for_the_refusal(self) -> None:
        context = context_with_sync(1, completed_at=None)
        stale = context.entry_bar_closed_at - timedelta(minutes=8)
        decision = self._evaluate(stale)
        failed_hard = [c.name for c in decision.evaluation.checks if c.hard and not c.ok]
        assert failed_hard == ["entry_bar_is_final"]


class TestSyncCompletionLookup:
    """The lookup itself, against a real (temporary) database."""

    def _insert_run(
        self, repos, symbol: str, timeframe: str, status: str, completed_at
    ) -> None:
        """Insert a finished run with an exact completion time.

        The public API stamps ``completed_at`` with the current clock, so the
        audit trail is written directly to pin the timestamps down.
        """
        repos.db.execute(
            "INSERT INTO data_sync_runs "
            "(symbol, timeframe, status, started_at, completed_at) VALUES (?, ?, ?, ?, ?)",
            (
                symbol,
                timeframe,
                status,
                to_db(completed_at - timedelta(minutes=1)),
                to_db(completed_at),
            ),
        )

    def test_empty_audit_trail_returns_none(self, repos) -> None:
        assert repos.sync_runs.last_successful_completion("EURUSD", "M15") is None

    def test_returns_newest_non_failed_completion(self, repos) -> None:
        base = datetime(2026, 10, 8, 12, 0, tzinfo=UTC)
        # A failed run did not fetch anything, so it must not count as coverage,
        # even though its completion time is the latest of all three.
        self._insert_run(repos, "EURUSD", "M15", "failed", base + timedelta(hours=5))
        self._insert_run(repos, "EURUSD", "M15", "success", base + timedelta(hours=1))
        # A different timeframe must not leak into the answer.
        self._insert_run(repos, "EURUSD", "H1", "success", base + timedelta(hours=9))
        # A different symbol likewise.
        self._insert_run(repos, "GBPUSD", "M15", "success", base + timedelta(hours=3))

        assert repos.sync_runs.last_successful_completion(
            "EURUSD", "M15"
        ) == base + timedelta(hours=1)
        assert repos.sync_runs.last_successful_completion(
            "EURUSD", "H1"
        ) == base + timedelta(hours=9)
        assert repos.sync_runs.last_successful_completion(
            "GBPUSD", "M15"
        ) == base + timedelta(hours=3)
        assert repos.sync_runs.last_successful_completion("XAUUSD", "M15") is None

    def test_running_run_is_not_coverage(self, repos) -> None:
        base = datetime(2026, 10, 8, 12, 0, tzinfo=UTC)
        self._insert_run(repos, "EURUSD", "M15", "success", base)
        # A run in progress has no completed_at, so it cannot be coverage yet.
        repos.db.execute(
            "INSERT INTO data_sync_runs (symbol, timeframe, status, started_at) "
            "VALUES (?, ?, ?, ?)",
            ("EURUSD", "M15", "running", to_db(base + timedelta(hours=2))),
        )
        assert repos.sync_runs.last_successful_completion("EURUSD", "M15") == base

    def test_empty_run_is_not_coverage(self, repos) -> None:
        base = datetime(2026, 10, 8, 12, 0, tzinfo=UTC)
        self._insert_run(repos, "EURUSD", "M15", "success", base)
        # A later run that returned zero candles proves nothing about the bar.
        self._insert_run(repos, "EURUSD", "M15", "empty", base + timedelta(hours=3))
        assert repos.sync_runs.last_successful_completion("EURUSD", "M15") == base

    def test_partial_run_counts_as_coverage(self, repos) -> None:
        base = datetime(2026, 10, 8, 12, 0, tzinfo=UTC)
        # A partial run did store candles for this symbol/timeframe, so it did
        # re-read them.
        self._insert_run(repos, "EURUSD", "M15", "partial", base + timedelta(hours=3))
        assert repos.sync_runs.last_successful_completion(
            "EURUSD", "M15"
        ) == base + timedelta(hours=3)


class TestHistoricalBarsStayUsable:
    """The guard must not make historical analysis impossible."""

    def test_a_later_sync_covers_every_earlier_bar(self) -> None:
        # Any sync that completed after a historical bar closed confirms it, so
        # the newest bar of a replay is covered by the most recent sync.
        frames = scenario_frames(1)
        context = build_context(
            "EURUSD", frames, StrategySettings(), SCENARIO_NOW, last_sync_completed_at=utc_now()
        )
        last_entry = frames["M15"]["timestamp"].iloc[-1].to_pydatetime()
        assert context.candle_timestamp == last_entry
        assert context.entry_bar_is_final is True

    def test_no_closed_candle_in_the_entry_frame_raises(self) -> None:
        # The entry frame must contain at least one bar whose open time has
        # passed; otherwise there is nothing to anchor a signal to.
        frames = scenario_frames(1)
        frames["M15"] = frames["M15"].iloc[0:0]
        with pytest.raises(InsufficientDataError):
            build_context(
                "EURUSD",
                frames,
                StrategySettings(),
                SCENARIO_NOW,
                last_sync_completed_at=utc_now(),
            )

    def test_thin_history_is_a_problem_not_a_crash(self) -> None:
        # Too few bars is a data-availability problem reported on the context,
        # not an exception: the engine refuses to signal via `problems`.
        frames = scenario_frames(1)
        frames["M15"] = frames["M15"].tail(3)
        context = build_context(
            "EURUSD", frames, StrategySettings(), SCENARIO_NOW, last_sync_completed_at=utc_now()
        )
        assert context.entry_bar_is_final is True
        assert context.problems, "thin history must be reported as a problem"
        assert STRATEGY.evaluate(context).signal_type == "WAIT"


class TestJournalContract:
    """The documented contract of the plan columns in the journal.

    Found during QA: ``signals`` rows with ``signal_type='WAIT'`` do carry
    ``reference_entry_price``, ``stop_loss``, ``take_profit`` and
    ``risk_reward_ratio``, because the assessed candidate produced a valid plan
    and the refusal came from a different requirement. Reading a non-NULL stop
    loss as "a trade happened" would therefore act on a refused signal, so the
    invariant is pinned here: only ``signal_type`` marks a signal as actionable.
    """

    def test_a_wait_row_still_records_the_rejected_plan(self) -> None:
        # The favourable scenario scores a maximal BUY, so it is turned into a
        # WAIT purely by the threshold. The plan stays valid either way.
        strict = TrendPullbackV1(settings=StrategySettings(min_signal_score=99.0))
        decision = strict.evaluate(context_with_sync(1, completed_at=utc_now()))

        assert decision.signal_type == "WAIT"
        assert decision.plan is not None
        assert decision.plan.valid is True
        assert decision.plan.stop_loss > 0
        assert decision.is_actionable is False, "a WAIT must never be actionable"

    def test_is_actionable_agrees_with_signal_type(self) -> None:
        allowed = TrendPullbackV1(settings=StrategySettings()).evaluate(
            context_with_sync(1, completed_at=utc_now())
        )
        refused = TrendPullbackV1(settings=StrategySettings(min_signal_score=99.0)).evaluate(
            context_with_sync(1, completed_at=utc_now())
        )

        assert allowed.signal_type == "BUY" and allowed.is_actionable is True
        assert refused.signal_type == "WAIT" and refused.is_actionable is False

    def test_the_schema_documents_that_plan_columns_are_not_trades(self) -> None:
        import inspect

        from app.database import schema

        source = inspect.getsource(schema)
        assert "NOT a trade record" in source
        assert "assessed and REJECTED" in source
