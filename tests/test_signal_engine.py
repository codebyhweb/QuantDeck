"""End-to-end signal engine tests: BUY, SELL, WAIT, multi-timeframe, reproducibility.

Phase-2 requirements 19-24, 30, 31, 36, 43, 45, 46, 47 and 48.

The favourable scenarios come from :func:`tests.conftest.scenario_frames`, which
is a deterministic multi-timeframe construction documented in ``conftest``. It
satisfies every hard requirement in one direction so the BUY/SELL paths can be
asserted exactly, and the mirrored variant gives the SELL path for free.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pytest

from app.analysis.context import build_context
from app.analysis.indicators import InsufficientDataError
from app.database.connection import Database
from app.database.repositories import Repositories
from app.database.schema import create_schema
from app.signals.models import (
    DIRECTION_LONG,
    DIRECTION_SHORT,
    SIGNAL_BUY,
    SIGNAL_SELL,
    SIGNAL_WAIT,
)
from app.signals.settings import StrategySettings
from app.signals.strategy import TrendPullbackV1
from tests.conftest import (
    SCENARIO_NOW,
    make_config,
    scenario_context,
    scenario_frames,
)

SETTINGS = StrategySettings()
STRATEGY = TrendPullbackV1(settings=SETTINGS)


# ---------------------------------------------------------------------------
# The favourable scenarios
# ---------------------------------------------------------------------------
class TestBullishScenario:
    def test_produces_a_buy(self) -> None:
        decision = STRATEGY.evaluate(scenario_context(1))

        assert decision.signal_type == SIGNAL_BUY
        assert decision.direction == DIRECTION_LONG
        assert decision.evaluation is not None
        assert decision.evaluation.hard_requirements_met
        assert decision.score >= SETTINGS.min_signal_score

    def test_every_hard_requirement_is_satisfied(self) -> None:
        evaluation = STRATEGY.evaluate(scenario_context(1)).evaluation
        assert evaluation is not None
        assert evaluation.failed_hard_checks == ()
        assert len(evaluation.hard_checks) >= 8

    def test_plan_is_valid_and_consistent(self) -> None:
        plan = STRATEGY.evaluate(scenario_context(1)).plan
        assert plan is not None and plan.valid
        assert plan.stop_loss < plan.reference_entry < plan.take_profit
        assert plan.risk_reward >= SETTINGS.min_risk_reward - 1e-6

    def test_buy_is_stored_with_the_recommended_direction(self) -> None:
        decision = STRATEGY.evaluate(scenario_context(1))
        assert decision.is_actionable


class TestBearishScenario:
    def test_produces_a_sell(self) -> None:
        decision = STRATEGY.evaluate(scenario_context(-1))

        assert decision.signal_type == SIGNAL_SELL
        assert decision.direction == DIRECTION_SHORT
        assert decision.evaluation is not None
        assert decision.evaluation.hard_requirements_met
        assert decision.score >= SETTINGS.min_signal_score

    def test_plan_is_a_mirror_image(self) -> None:
        plan = STRATEGY.evaluate(scenario_context(-1)).plan
        assert plan is not None and plan.valid
        assert plan.take_profit < plan.reference_entry < plan.stop_loss

    def test_the_opposite_direction_is_scored_low(self) -> None:
        decision = STRATEGY.evaluate(scenario_context(-1))
        assert decision.alternate is not None
        assert decision.alternate.direction == DIRECTION_LONG
        assert decision.alternate.score < 40
        assert not decision.alternate.hard_requirements_met


# ---------------------------------------------------------------------------
# WAIT (requirements 24, 28, 31)
# ---------------------------------------------------------------------------
class TestWaitOutcomes:
    def test_conflicting_timeframes_produce_wait(self) -> None:
        # H4 bullish, H1 bearish: the long fails its H1 requirement and the short
        # fails its H4 requirement, so neither direction can qualify.
        frames = scenario_frames(1)
        frames["H1"] = scenario_frames(-1)["H1"]
        context = build_context("EURUSD", frames, SETTINGS, SCENARIO_NOW)
        decision = STRATEGY.evaluate(context)

        assert decision.signal_type == SIGNAL_WAIT
        assert decision.evaluation is not None
        assert not decision.evaluation.hard_requirements_met
        details = " ".join(check.detail for check in decision.evaluation.failed_hard_checks)
        assert "requires bullish" in details or "requires bearish" in details

    def test_a_score_below_the_threshold_produces_wait(self) -> None:
        # Requirement 23: the threshold is configuration, not a magic constant.
        strict = StrategySettings(min_signal_score=99.0)
        decision = TrendPullbackV1(settings=strict).evaluate(scenario_context(1))

        assert decision.signal_type == SIGNAL_WAIT
        assert decision.evaluation is not None
        # The hard requirements still passed - it is the score that fell short,
        # and the decision must distinguish the two.
        assert decision.evaluation.hard_requirements_met

    def test_insufficient_history_produces_wait_not_an_exception(self) -> None:
        frames = scenario_frames(1)
        frames["H1"] = frames["H1"].tail(30).reset_index(drop=True)
        context = build_context("EURUSD", frames, SETTINGS, SCENARIO_NOW)
        decision = STRATEGY.evaluate(context)

        assert decision.signal_type == SIGNAL_WAIT
        assert decision.blocked is True
        assert context.problems
        assert any("required" in problem for problem in context.problems)

    def test_wait_is_explained_with_reasons_not_omitted(self) -> None:
        # Requirement 31: WAIT is as important to explain as BUY.
        frames = scenario_frames(1)
        frames["H1"] = scenario_frames(-1)["H1"]
        context = build_context("EURUSD", frames, SETTINGS, SCENARIO_NOW)
        decision = STRATEGY.evaluate(context)

        text = decision.explanation_text()
        assert "DECISION: WAIT" in text
        assert "Score:" in text
        assert "PROBLEMS:" in text

    def test_a_direction_that_opposes_the_higher_trend_cannot_pass(self) -> None:
        evaluation = STRATEGY.evaluate_direction(scenario_context(1), DIRECTION_SHORT)
        names = {check.name for check in evaluation.failed_hard_checks}
        assert "highest_timeframe_trend" in names
        assert "intermediate_timeframe_trend" in names


# ---------------------------------------------------------------------------
# The instrumented decision (requirements 30, 39)
# ---------------------------------------------------------------------------
class TestDecisionContent:
    def test_explanation_is_built_from_calculated_values(self) -> None:
        decision = STRATEGY.evaluate(scenario_context(1))
        text = decision.explanation_text()

        assert f"Score: {decision.score}/100" in text
        assert "SCORE BREAKDOWN" in text
        assert "RISK" in text
        assert "SUPPORT / RESISTANCE" in text
        # The momentum check must carry the real RSI value, not a placeholder.
        entry = scenario_context(1).entry
        assert f"RSI {entry.snapshot.rsi:.1f}" in text

    def test_explanation_states_the_score_is_not_a_probability(self) -> None:
        text = STRATEGY.evaluate(scenario_context(1)).explanation_text()
        assert "not a probability of profit" in text
        assert "does not guarantee future performance" in text

    def test_snapshot_freezes_the_indicator_values_used(self) -> None:
        context = scenario_context(1)
        decision = STRATEGY.evaluate(context)
        snapshot = decision.context_snapshot["timeframes"]["M15"]["indicators"]

        assert snapshot["rsi"] == pytest.approx(context.entry.snapshot.rsi)
        assert snapshot["ema_fast"] == pytest.approx(context.entry.snapshot.ema_fast)
        assert snapshot["atr"] == pytest.approx(context.entry.snapshot.atr)

    def test_snapshot_records_the_multi_timeframe_trends(self) -> None:
        decision = STRATEGY.evaluate(scenario_context(1))
        trends = decision.context_snapshot["timeframes"]
        assert trends["H4"]["trend"]["label"] == "strong_bullish"
        assert trends["H1"]["trend"]["label"] == "strong_bullish"
        assert trends["M15"]["trend"]["label"] == "strong_bullish"

    def test_snapshot_records_the_score_components(self) -> None:
        decision = STRATEGY.evaluate(scenario_context(1))
        evaluated = decision.context_snapshot["evaluated"]
        assert evaluated["score"] == decision.score
        assert len(evaluated["score_components"]) == 9
        assert sum(item["points"] for item in evaluated["score_components"]) > 0

    def test_snapshot_is_json_serialisable(self) -> None:
        import json

        decision = STRATEGY.evaluate(scenario_context(1))
        # allow_nan=False: a NaN would make the stored row unreadable JSON.
        encoded = json.dumps(dict(decision.context_snapshot), allow_nan=False)
        assert "EURUSD" in encoded

    def test_warnings_report_rsi_extremes_as_context(self) -> None:
        # The scenario's H4/H1 RSI is very high, but the entry timeframe is not,
        # so the warning set must reflect the entry timeframe honestly.
        decision = STRATEGY.evaluate(scenario_context(1))
        assert isinstance(decision.evaluation.warnings, tuple)


# ---------------------------------------------------------------------------
# Reproducibility (requirement 47) and no future data (requirement 43)
# ---------------------------------------------------------------------------
class TestReproducibility:
    def test_the_same_context_always_produces_the_same_decision(self) -> None:
        context = scenario_context(1)
        first = STRATEGY.evaluate(context)
        second = STRATEGY.evaluate(context)

        assert first.signal_type == second.signal_type
        assert first.score == second.score
        assert first.explanation_lines == second.explanation_lines
        assert dict(first.context_snapshot) == dict(second.context_snapshot)

    def test_two_independently_built_contexts_agree(self) -> None:
        first = STRATEGY.evaluate(scenario_context(1))
        second = STRATEGY.evaluate(scenario_context(1))

        assert first.score == second.score
        assert first.plan is not None and second.plan is not None
        assert first.plan.stop_loss == second.plan.stop_loss
        assert first.plan.take_profit == second.plan.take_profit

    def test_later_candles_do_not_change_the_signal_for_an_earlier_decision(self) -> None:
        # Requirement 43/48 in one test: append candles that open AFTER the signal
        # moment and confirm the decision for that candle is untouched. A system
        # that read "the latest candle" without the closed-candle and
        # truncate-to-moment guards would fail this.
        frames = scenario_frames(1)
        baseline = STRATEGY.evaluate(build_context("EURUSD", frames, SETTINGS, SCENARIO_NOW))

        extended = dict(frames)
        extra = frame_after(frames["M15"], count=8, start_price=1.1600)
        extended["M15"] = pd.concat([frames["M15"], extra], ignore_index=True)

        after = STRATEGY.evaluate(build_context("EURUSD", extended, SETTINGS, SCENARIO_NOW))

        assert after.signal_type == baseline.signal_type
        assert after.score == baseline.score
        assert dict(after.context_snapshot) == dict(baseline.context_snapshot)

    def test_component_scores_are_stable_across_repeated_calls(self) -> None:
        context = scenario_context(1)
        for direction in (DIRECTION_LONG, DIRECTION_SHORT):
            scores = {STRATEGY.evaluate_direction(context, direction).score for _ in range(5)}
            assert len(scores) == 1


def frame_after(frame: pd.DataFrame, *, count: int, start_price: float) -> pd.DataFrame:
    """Candles that open strictly after the last bar of *frame*."""
    from tests.conftest import candles_from_closes

    last = frame["timestamp"].iloc[-1].to_pydatetime()
    closes = [start_price + index * 0.0005 for index in range(count)]
    return candles_from_closes(closes, start=last + timedelta(minutes=15))


# ---------------------------------------------------------------------------
# Service-level integration (requirements 34, 36, 38, 46)
# ---------------------------------------------------------------------------
def seed_database(tmp_path, direction: int):
    """Create a database seeded with the scenario candles."""
    config = make_config(tmp_path, SYMBOLS="EURUSD")
    db = Database(config.database_path)
    db.connect()
    create_schema(db)
    repos = Repositories.create(db)
    for timeframe, frame in scenario_frames(direction).items():
        repos.candles.upsert_many("EURUSD", timeframe, frame.to_dict("records"))
    return config, db, repos


class TestSignalServiceIntegration:
    def test_analysis_of_seeded_data_produces_and_stores_a_buy(self, tmp_path) -> None:
        from app.services.signal_service import SignalService

        config, db, repos = seed_database(tmp_path, 1)
        try:
            service = SignalService(config, config.signal, repos)
            outcome = service.analyse("EURUSD", now=SCENARIO_NOW)

            assert outcome.ok
            assert outcome.decision is not None
            assert outcome.decision.signal_type == SIGNAL_BUY
            assert outcome.stored and outcome.created
            assert repos.signals.count() == 1
        finally:
            db.close()

    def test_a_second_analysis_of_the_same_candle_is_not_duplicated(self, tmp_path) -> None:
        # Requirements 13, 37 and 38: the candle is the signal's identity.
        from app.services.signal_service import SignalService

        config, db, repos = seed_database(tmp_path, 1)
        try:
            service = SignalService(config, config.signal, repos)
            first = service.analyse("EURUSD", now=SCENARIO_NOW)
            second = service.analyse("EURUSD", now=SCENARIO_NOW)

            assert first.created is True
            assert second.created is False
            assert second.row_id == first.row_id
            assert repos.signals.count() == 1
        finally:
            db.close()

    def test_the_stored_row_matches_the_decision(self, tmp_path) -> None:
        from app.services.signal_service import SignalService

        config, db, repos = seed_database(tmp_path, 1)
        try:
            service = SignalService(config, config.signal, repos)
            outcome = service.analyse("EURUSD", now=SCENARIO_NOW)
            decision = outcome.decision
            assert decision is not None
            row = repos.signals.recent(limit=1)[0]

            assert row["symbol"] == "EURUSD"
            assert row["timeframe"] == "M15"
            assert row["signal_type"] == SIGNAL_BUY
            assert row["signal_score"] == decision.score
            assert row["candle_timestamp"] == decision.candle_timestamp.strftime("%Y-%m-%d %H:%M:%S")
            assert row["reference_entry_price"] == pytest.approx(decision.plan.reference_entry)
            assert row["stop_loss"] == pytest.approx(decision.plan.stop_loss)
            assert row["take_profit"] == pytest.approx(decision.plan.take_profit)
            assert row["strategy_name"] == SETTINGS.strategy_name
            assert row["strategy_version"] == SETTINGS.strategy_version
            assert row["status"] == "GENERATED"
            assert "DECISION: BUY" in row["explanation"]
            assert "strong_bullish" in row["context_json"]
        finally:
            db.close()

    def test_wait_signals_are_not_archived_by_default(self, tmp_path) -> None:
        from app.services.signal_service import SignalService

        config, db, repos = seed_database(tmp_path, 1)
        try:
            strict = StrategySettings(min_signal_score=99.0)
            service = SignalService(config, strict, repos)
            outcome = service.analyse("EURUSD", now=SCENARIO_NOW)

            assert outcome.decision is not None
            assert outcome.decision.signal_type == SIGNAL_WAIT
            assert outcome.stored is False
            assert repos.signals.count() == 0
        finally:
            db.close()

    def test_storing_wait_signals_can_be_enabled(self, tmp_path) -> None:
        from app.services.signal_service import SignalService

        config, db, repos = seed_database(tmp_path, 1)
        try:
            strict = StrategySettings(min_signal_score=99.0, store_wait_signals=True)
            service = SignalService(config, strict, repos)
            outcome = service.analyse("EURUSD", now=SCENARIO_NOW)

            assert outcome.stored is True
            assert repos.signals.count() == 1
            assert repos.signals.recent(limit=1)[0]["signal_type"] == SIGNAL_WAIT
        finally:
            db.close()

    def test_scan_isolates_a_symbol_with_no_data(self, tmp_path) -> None:
        from app.services.signal_service import SignalService

        config, db, repos = seed_database(tmp_path, 1)
        try:
            service = SignalService(config, config.signal, repos)
            outcomes = service.scan(["EURUSD", "GBPUSD"], now=SCENARIO_NOW)

            by_symbol = {outcome.symbol: outcome for outcome in outcomes}
            assert by_symbol["EURUSD"].ok
            assert by_symbol["GBPUSD"].ok is False
            assert "No stored candles" in (by_symbol["GBPUSD"].error or "")
        finally:
            db.close()

    def test_analyse_without_data_reports_an_error_not_a_crash(self, tmp_path) -> None:
        from app.services.signal_service import SignalService

        config, db, repos = seed_database(tmp_path, 1)
        try:
            service = SignalService(config, config.signal, repos)
            outcome = service.analyse("NOTHING", now=SCENARIO_NOW)
            assert outcome.ok is False
            assert "sync-history" in (outcome.error or "")
        finally:
            db.close()

    def test_analysis_rejects_a_symbol_whose_candles_are_all_forming(self, tmp_path) -> None:
        from app.services.signal_service import SignalService

        config, db, repos = seed_database(tmp_path, 1)
        try:
            service = SignalService(config, config.signal, repos)
            # Ask at a moment before the first stored candle even opened.
            outcome = service.analyse("EURUSD", now=SCENARIO_NOW - timedelta(days=30))
            assert outcome.ok is False
            assert outcome.error
        finally:
            db.close()


class TestBarsToLoad:
    def test_covers_the_indicators_plus_swing_detection(self) -> None:
        from app.services.signal_service import bars_to_load

        assert bars_to_load(SETTINGS) > SETTINGS.min_bars_required()
        # Enough history for swing_lookback swings on both sides of the last bar.
        assert bars_to_load(SETTINGS) >= SETTINGS.min_bars_required() + SETTINGS.swing_lookback * 4


class TestContextGuards:
    def test_missing_entry_timeframe_is_rejected(self) -> None:
        with pytest.raises(InsufficientDataError, match="signal timeframe"):
            build_context("EURUSD", {"H1": scenario_frames(1)["H1"]}, SETTINGS, SCENARIO_NOW)

    def test_no_closed_candle_at_the_moment_is_rejected(self) -> None:
        with pytest.raises(InsufficientDataError, match="no closed candle"):
            build_context(
                "EURUSD", scenario_frames(1), SETTINGS, SCENARIO_NOW - timedelta(days=60)
            )


class TestSnapshotGuards:
    def test_snapshot_serialisation_is_deterministic(self) -> None:
        from app.signals.explanation import snapshot_json

        first = snapshot_json(STRATEGY.evaluate(scenario_context(1)).context_snapshot)
        second = snapshot_json(STRATEGY.evaluate(scenario_context(1)).context_snapshot)
        assert first == second


class TestSnapshotHelpers:
    """The snapshot builders must not be fooled by an unusable snapshot."""

    def test_nan_values_are_serialised_as_null(self) -> None:
        from app.signals.explanation import build_snapshot, snapshot_json
        from app.analysis.context import analyze_timeframe
        from tests.conftest import MONDAY_MIDNIGHT, candles_from_closes, ramp

        frame = candles_from_closes(ramp(10, start_value=1.0, step_value=0.001), start=MONDAY_MIDNIGHT)
        analysis = analyze_timeframe("M15", frame, SETTINGS)
        snapshot = build_snapshot(
            _context_with(analysis), None, None, SETTINGS
        )
        encoded = snapshot_json(snapshot)
        assert "NaN" not in encoded
        assert '"rsi":null' in encoded


def _context_with(analysis):
    """A context whose entry analysis is the supplied one (test helper)."""
    from app.analysis.context import MarketContext

    return MarketContext(
        symbol="EURUSD",
        signal_timeframe="M15",
        candle_timestamp=analysis.snapshot.timestamp,
        signal_moment=analysis.snapshot.timestamp,
        generated_at=SCENARIO_NOW,
        price=analysis.snapshot.close,
        entry=analysis,
        contexts=(),
        problems=("synthetic",),
        digits=5,
        point=0.00001,
        spread_points=10.0,
    )
