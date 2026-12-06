"""Signal scoring and risk-calculation tests.

Phase-2 requirements 22, 25-28, 41 and 45. Every component is exercised
directly with explicit values, so the documented ladder in
:mod:`app.signals.scoring` is pinned rule by rule rather than inferred from a
candle series that happens to produce it.
"""

from __future__ import annotations

import pytest

from app.analysis.levels import analyze_levels
from app.signals.models import DIRECTION_LONG, DIRECTION_SHORT
from app.signals.risk import (
    build_risk_plan,
    risk_reward_satisfied,
    room_satisfied,
)
from app.signals.scoring import (
    alignment_fraction,
    momentum_fraction,
    pullback_fraction,
    risk_reward_fraction,
    score_candidate,
    structure_fraction,
    volatility_fraction,
)
from app.signals.settings import TREND_BULLISH, TREND_STRONG_BULLISH, StrategySettings
from tests.conftest import scenario_context

SETTINGS = StrategySettings()


class _Levels:
    """Minimal stand-in for the level context accepted by the risk module."""

    def __init__(self, highs, lows) -> None:
        self.swing_highs = tuple(highs)
        self.swing_lows = tuple(lows)


# ---------------------------------------------------------------------------
# Risk: entry, stop, target (requirements 25, 26, 27)
# ---------------------------------------------------------------------------
class TestRiskPlan:
    def test_long_stop_is_below_entry_and_target_is_two_r(self) -> None:
        plan = build_risk_plan(direction=DIRECTION_LONG, entry=1.10000, atr=0.00100, settings=SETTINGS)

        assert plan.valid
        assert plan.stop_loss == pytest.approx(1.10000 - 0.0015)
        assert plan.risk == pytest.approx(0.0015)
        assert plan.take_profit == pytest.approx(1.10000 + 0.0015 * SETTINGS.min_risk_reward)
        assert plan.risk_reward == pytest.approx(SETTINGS.min_risk_reward)

    def test_short_stop_is_above_entry_and_target_is_two_r(self) -> None:
        plan = build_risk_plan(direction=DIRECTION_SHORT, entry=1.10000, atr=0.00100, settings=SETTINGS)

        assert plan.stop_loss == pytest.approx(1.10000 + 0.0015)
        assert plan.take_profit == pytest.approx(1.10000 - 0.0015 * SETTINGS.min_risk_reward)
        assert plan.risk_reward == pytest.approx(SETTINGS.min_risk_reward)

    def test_reference_entry_is_the_candle_close_and_is_labelled_as_such(self) -> None:
        plan = build_risk_plan(direction=DIRECTION_LONG, entry=1.12345, atr=0.0002, settings=SETTINGS)
        assert plan.reference_entry == pytest.approx(1.12345)
        # Nothing in the plan claims this is a guaranteed fill price.
        assert "reference entry" in plan.describe()[0]

    def test_stop_multiplier_comes_from_configuration(self) -> None:
        wider = StrategySettings(atr_stop_multiplier=3.0)
        plan = build_risk_plan(direction=DIRECTION_LONG, entry=1.10000, atr=0.00100, settings=wider)
        assert plan.risk == pytest.approx(0.0030)
        assert plan.stop_distance_atr == 3.0

    def test_minimum_risk_reward_comes_from_configuration(self) -> None:
        three_r = StrategySettings(min_risk_reward=3.0)
        plan = build_risk_plan(direction=DIRECTION_LONG, entry=1.10000, atr=0.00100, settings=three_r)
        assert plan.risk_reward == pytest.approx(3.0)
        assert risk_reward_satisfied(plan, three_r)

    def test_invalid_plan_when_atr_is_unavailable(self) -> None:
        # Requirement 26/28: without ATR there is no volatility-scaled stop, so
        # the setup must be refused rather than given an arbitrary distance.
        plan = build_risk_plan(direction=DIRECTION_LONG, entry=1.10000, atr=None, settings=SETTINGS)
        assert plan.valid is False
        assert risk_reward_satisfied(plan, SETTINGS) is False
        assert "ATR" in (plan.reason or "")

    def test_zero_atr_is_rejected(self) -> None:
        plan = build_risk_plan(direction=DIRECTION_LONG, entry=1.10000, atr=0.0, settings=SETTINGS)
        assert plan.valid is False

    def test_unknown_direction_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="direction"):
            build_risk_plan(direction="SIDEWAYS", entry=1.1, atr=0.001, settings=SETTINGS)

    def test_prices_are_internally_consistent(self) -> None:
        # R:R is recomputed from the stored prices, so a reader can reproduce it.
        plan = build_risk_plan(direction=DIRECTION_LONG, entry=1.10000, atr=0.00100, settings=SETTINGS)
        recomputed = abs(plan.take_profit - plan.reference_entry) / abs(
            plan.reference_entry - plan.stop_loss
        )
        assert recomputed == pytest.approx(plan.risk_reward, abs=1e-6)


class TestLevelRoom:
    """Requirement 28: the target has to fit before the next level."""

    def test_room_is_measured_in_r_multiples(self) -> None:
        levels = analyze_levels(1.10000, _Levels(highs=(1.10300,), lows=()), atr=0.00100)  # type: ignore[arg-type]
        plan = build_risk_plan(
            direction=DIRECTION_LONG, entry=1.10000, atr=0.00100, settings=SETTINGS, levels=levels
        )
        # 0.0030 of room against 0.0015 of risk is 2R.
        assert plan.room_r == pytest.approx(2.0)
        assert room_satisfied(plan, SETTINGS)

    def test_too_little_room_vetoes_the_setup(self) -> None:
        levels = analyze_levels(1.10000, _Levels(highs=(1.10050,), lows=()), atr=0.00100)  # type: ignore[arg-type]
        plan = build_risk_plan(
            direction=DIRECTION_LONG, entry=1.10000, atr=0.00100, settings=SETTINGS, levels=levels
        )
        assert plan.room_r is not None and plan.room_r < SETTINGS.min_level_room_r
        assert room_satisfied(plan, SETTINGS) is False

    def test_no_opposing_level_is_clear_air_not_a_failure(self) -> None:
        plan = build_risk_plan(direction=DIRECTION_LONG, entry=1.10000, atr=0.00100, settings=SETTINGS)
        assert plan.room_r is None
        assert room_satisfied(plan, SETTINGS) is True
        assert risk_reward_fraction(plan, DIRECTION_LONG, SETTINGS)[0] == pytest.approx(1.0)

    def test_a_short_measures_room_to_support(self) -> None:
        levels = analyze_levels(1.10000, _Levels(highs=(), lows=(1.09700,)), atr=0.00100)  # type: ignore[arg-type]
        plan = build_risk_plan(
            direction=DIRECTION_SHORT, entry=1.10000, atr=0.00100, settings=SETTINGS, levels=levels
        )
        assert plan.room_r == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Scoring components (requirements 22, 41)
# ---------------------------------------------------------------------------
class TestAlignmentFraction:
    def test_strong_alignment_earns_full_weight(self) -> None:
        fraction, detail = alignment_fraction(TREND_STRONG_BULLISH, DIRECTION_LONG)
        assert fraction == pytest.approx(1.0)
        assert "fully" in detail

    def test_plain_alignment_earns_sixty_percent(self) -> None:
        assert alignment_fraction(TREND_BULLISH, DIRECTION_LONG)[0] == pytest.approx(0.6)

    def test_opposing_trend_earns_nothing(self) -> None:
        assert alignment_fraction(TREND_STRONG_BULLISH, DIRECTION_SHORT)[0] == 0.0

    def test_neutral_earns_nothing(self) -> None:
        assert alignment_fraction("neutral", DIRECTION_LONG)[0] == 0.0

    def test_unknown_earns_nothing_and_says_so(self) -> None:
        fraction, detail = alignment_fraction(None, DIRECTION_LONG)
        assert fraction == 0.0
        assert "not determinable" in detail


class TestPullbackFraction:
    """The ladder that gives the strategy its name.

    The rungs follow the measured distribution of ``(close - EMA20) / ATR`` on
    real data: median +0.5 ATR, mean absolute 1.0 ATR, 95th percentile +2.5.
    """

    def test_a_wick_into_ema_fast_that_closes_back_above_is_the_best_case(self) -> None:
        snapshot = scenario_context(1).entry.snapshot
        # Force a genuine touch: the low reaches the fast average.
        fraction, detail = pullback_fraction(
            _snapshot(snapshot, low=snapshot.ema_fast, close=snapshot.ema_fast + 0.00002),
            DIRECTION_LONG,
            SETTINGS,
        )
        assert fraction == pytest.approx(1.0)
        assert "textbook pullback" in detail

    def test_a_touch_must_never_score_below_a_near_miss(self) -> None:
        # Regression guard: an earlier ladder gave the textbook touch 0.9 and a
        # mere approach 1.0, contradicting the component's own documentation.
        snapshot = scenario_context(1).entry.snapshot
        touched = pullback_fraction(
            _snapshot(snapshot, low=snapshot.ema_fast, close=snapshot.ema_fast + 0.00002),
            DIRECTION_LONG,
            SETTINGS,
        )[0]
        near_miss = pullback_fraction(
            _snapshot(snapshot, low=snapshot.ema_fast + 0.00010, close=snapshot.ema_fast + 0.00002),
            DIRECTION_LONG,
            SETTINGS,
        )[0]
        assert touched > near_miss

    def test_tight_to_the_average_scores_just_below_a_touch(self) -> None:
        fraction, _ = pullback_fraction(
            _snapshot_value(close=1.10020, ema_fast=1.10000, ema_slow=1.09900, atr=0.00100, low=1.10010),
            DIRECTION_LONG,
            SETTINGS,
        )
        assert fraction == pytest.approx(0.85)

    def test_within_the_normal_pullback_band(self) -> None:
        fraction, _ = pullback_fraction(
            _snapshot_value(close=1.10080, ema_fast=1.10000, ema_slow=1.09900, atr=0.00100, low=1.10050),
            DIRECTION_LONG,
            SETTINGS,
        )
        assert fraction == pytest.approx(0.65)

    def test_mildly_extended(self) -> None:
        fraction, _ = pullback_fraction(
            _snapshot_value(close=1.10150, ema_fast=1.10000, ema_slow=1.09900, atr=0.00100, low=1.10100),
            DIRECTION_LONG,
            SETTINGS,
        )
        assert fraction == pytest.approx(0.3)

    def test_extended_earns_nothing(self) -> None:
        fraction, detail = pullback_fraction(
            _snapshot_value(close=1.10400, ema_fast=1.10000, ema_slow=1.09900, atr=0.00100, low=1.10300),
            DIRECTION_LONG,
            SETTINGS,
        )
        assert fraction == 0.0
        assert "chasing" in detail

    def test_closing_below_ema_fast_but_above_ema_slow_still_counts(self) -> None:
        fraction, _ = pullback_fraction(
            _snapshot_value(close=1.09950, ema_fast=1.10000, ema_slow=1.09900, atr=0.00100, low=1.09920),
            DIRECTION_LONG,
            SETTINGS,
        )
        assert fraction == pytest.approx(0.5)

    def test_closing_through_ema_slow_earns_nothing(self) -> None:
        fraction, detail = pullback_fraction(
            _snapshot_value(close=1.09800, ema_fast=1.10000, ema_slow=1.09900, atr=0.00100, low=1.09750),
            DIRECTION_LONG,
            SETTINGS,
        )
        assert fraction == 0.0
        assert "structure broken" in detail

    def test_short_is_the_mirror(self) -> None:
        # Price 0.8 ATR below EMA_fast without the high reaching it.
        fraction, _ = pullback_fraction(
            _snapshot_value(close=1.10020, ema_fast=1.10100, ema_slow=1.10200, atr=0.00100, low=1.09990, high=1.10060),
            DIRECTION_SHORT,
            SETTINGS,
        )
        assert fraction == pytest.approx(0.65)

    def test_short_touch_is_also_best(self) -> None:
        # The high wicks up into EMA_fast and closes back below it.
        fraction, detail = pullback_fraction(
            _snapshot_value(close=1.10080, ema_fast=1.10100, ema_slow=1.10200, atr=0.00100, low=1.10000, high=1.10120),
            DIRECTION_SHORT,
            SETTINGS,
        )
        assert fraction == pytest.approx(1.0)
        assert "textbook pullback" in detail

    def test_unavailable_without_averages(self) -> None:
        from tests.conftest import make_snapshot

        fraction, detail = pullback_fraction(make_snapshot(), DIRECTION_LONG, SETTINGS)
        assert fraction == 0.0
        assert "cannot be measured" in detail


class TestMomentumFraction:
    def test_all_three_agreeing_is_full_marks(self) -> None:
        context = scenario_context(1)
        fraction, detail = momentum_fraction(context.entry.momentum, DIRECTION_LONG, SETTINGS)
        assert fraction == pytest.approx(1.0)
        assert "RSI" in detail and "ADX" in detail

    def test_unavailable_is_zero_with_a_reason(self) -> None:
        from app.analysis.momentum import analyze_momentum
        from tests.conftest import make_snapshot

        fraction, detail = momentum_fraction(
            analyze_momentum(make_snapshot(), SETTINGS), DIRECTION_LONG, SETTINGS
        )
        assert fraction == 0.0
        assert "unavailable" in detail


class TestStructureFraction:
    def test_aligned_structure_with_bos_is_full_marks(self) -> None:
        fraction, _ = structure_fraction(_structure("bullish", "bullish"), DIRECTION_LONG)
        assert fraction == pytest.approx(1.0)

    def test_aligned_without_bos_scores_less(self) -> None:
        assert structure_fraction(_structure("bullish", None), DIRECTION_LONG)[0] == pytest.approx(0.75)

    def test_ranging_with_bos(self) -> None:
        assert structure_fraction(_structure("range", "bullish"), DIRECTION_LONG)[0] == pytest.approx(0.6)

    def test_ranging_without_bos(self) -> None:
        assert structure_fraction(_structure("range", None), DIRECTION_LONG)[0] == pytest.approx(0.35)

    def test_opposing_structure_earns_nothing(self) -> None:
        assert structure_fraction(_structure("bearish", None), DIRECTION_LONG)[0] == 0.0


class TestVolatilityFraction:
    def test_normal_is_full_marks(self) -> None:
        from app.analysis.volatility import analyze_volatility
        from tests.conftest import bullish_snapshot

        assert volatility_fraction(analyze_volatility(bullish_snapshot(), SETTINGS))[0] == pytest.approx(1.0)

    def test_quiet_is_discounted(self) -> None:
        from app.analysis.volatility import analyze_volatility
        from tests.conftest import bullish_snapshot

        assert volatility_fraction(
            analyze_volatility(bullish_snapshot(atr_percent=0.005), SETTINGS)
        )[0] == pytest.approx(0.5)

    def test_elevated_is_discounted_harder(self) -> None:
        from app.analysis.volatility import analyze_volatility
        from tests.conftest import bullish_snapshot

        assert volatility_fraction(
            analyze_volatility(bullish_snapshot(atr_percent=0.9), SETTINGS)
        )[0] == pytest.approx(0.25)

    def test_unavailable_is_zero(self) -> None:
        from app.analysis.volatility import analyze_volatility
        from tests.conftest import make_snapshot

        assert volatility_fraction(analyze_volatility(make_snapshot(), SETTINGS))[0] == 0.0


class TestScoreAssembly:
    def test_components_and_total_are_reproducible(self) -> None:
        context = scenario_context(1)
        first = score_candidate(context, DIRECTION_LONG, None, SETTINGS)
        second = score_candidate(context, DIRECTION_LONG, None, SETTINGS)

        assert first.total == second.total
        assert [component.points for component in first.components] == [
            component.points for component in second.components
        ]

    def test_total_never_exceeds_one_hundred(self) -> None:
        breakdown = score_candidate(scenario_context(1), DIRECTION_LONG, None, SETTINGS)
        assert 0 <= breakdown.total <= 100

    def test_weights_are_reported_per_component(self) -> None:
        breakdown = score_candidate(scenario_context(1), DIRECTION_LONG, None, SETTINGS)
        names = [component.name for component in breakdown.components]
        assert names == [
            "h4_alignment",
            "h1_alignment",
            "m15_trend",
            "pullback",
            "momentum",
            "structure",
            "levels",
            "volatility",
            "risk_reward",
        ]

    def test_conflicting_conditions_produce_a_low_score(self) -> None:
        # Requirement 24: a long score computed against a bearish scenario must
        # collapse rather than average out to something respectable.
        breakdown = score_candidate(scenario_context(-1), DIRECTION_LONG, None, SETTINGS)
        assert breakdown.total < 40

    def test_reweighting_normalises_back_to_one_hundred(self) -> None:
        doubled = StrategySettings(
            weights=type(SETTINGS.weights)(
                h4_alignment=30, h1_alignment=30, m15_trend=30, pullback=20,
                momentum=30, structure=20, levels=20, volatility=10, risk_reward=10,
            )
        )
        breakdown = score_candidate(scenario_context(1), DIRECTION_LONG, None, doubled)
        assert 0 <= breakdown.total <= 100

    def test_breakdown_renders_every_component(self) -> None:
        breakdown = score_candidate(scenario_context(1), DIRECTION_LONG, None, SETTINGS)
        rendered = breakdown.render()
        assert len(rendered) == len(breakdown.components)
        assert all("/" in line for line in rendered)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _snapshot(snapshot, **overrides):
    """Copy a snapshot with overrides, preserving the dataclass contract."""
    import dataclasses

    return dataclasses.replace(snapshot, **overrides)


def _snapshot_value(*, close, ema_fast, ema_slow, atr, low, high=None):
    """Build a minimal snapshot for pullback-ladder tests."""
    from tests.conftest import make_snapshot

    return make_snapshot(
        close=close,
        high=high if high is not None else close + 0.00005,
        low=low,
        ema_fast=ema_fast,
        ema_slow=ema_slow,
        ema_long=ema_slow - 0.001,
        atr=atr,
    )


def _structure(label, bos):
    """A structure object with just the two fields ``structure_fraction`` reads."""
    from app.analysis.structure import MarketStructure

    return MarketStructure(
        available=True,
        label=label,
        bos=bos,
        swing_highs=(1.2,),
        swing_lows=(1.1,),
        higher_high=None,
        higher_low=None,
        lower_high=None,
        lower_low=None,
        last_swing_high=None,
        last_swing_low=None,
        confirmed_count=2,
    )
