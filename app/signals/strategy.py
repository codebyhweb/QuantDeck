"""Trend Pullback V1 - the Phase-2 deterministic strategy.

Phase-2 requirements 19-24, 28-31.

Idea
----
Trade with the higher-timeframe trend, entering after a pullback toward the
entry timeframe's fast average. Nothing about it is novel; what matters here is
that every condition is explicit, testable and reproducible, so Phase 3 can
measure whether the idea has any edge at all.

Structure of the decision
-------------------------
The strategy computes, for the long side and the short side independently:

1. **Hard requirements** - conditions that veto the direction outright
   (requirement 28 and the "do not force a BUY if conditions are incomplete"
   instruction). These are the trend agreement across H4/H1, price on the correct
   side of EMA_slow, momentum not severely opposed, structure not opposed, a
   usable ATR, a valid R:R, enough room before the nearest opposing level, and
   the optional spread cap.
2. **A score** - 0-100, grading how *well* the conditions are met. See
   :mod:`app.signals.scoring` for the weights and their reasoning.
3. **A signal** - ``BUY``/``SELL`` only when the direction passes every hard
   requirement *and* the score reaches ``MIN_SIGNAL_SCORE``. Otherwise ``WAIT``.

Because a long requires H4 to be bullish and a short requires H4 to be bearish,
at most one direction can ever pass its hard requirements. That is what makes the
choice unambiguous rather than a preference.

Conflicting timeframes (requirement 24)
---------------------------------------
``H4 bullish / H1 bearish / M15 bullish`` fails the long side's H1 requirement and
the short side's H4 requirement. Neither direction qualifies, so the result is
``WAIT`` with both failures listed. The engine prefers no trade over a weak one,
by construction rather than by a special case.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.analysis.context import MarketContext, TimeframeAnalysis
from app.analysis.structure import BOS_BEARISH, BOS_BULLISH, STRUCTURE_BEARISH
from app.analysis.volatility import VOLATILITY_HIGH, VOLATILITY_LOW
from app.logging_config import get_logger
from app.signals.explanation import build_snapshot, render_explanation
from app.signals.models import (
    DIRECTION_LONG,
    DIRECTION_SHORT,
    Check,
    CandidateEvaluation,
    RiskPlan,
    SIGNAL_BUY,
    SIGNAL_SELL,
    SIGNAL_WAIT,
    SignalDecision,
)
from app.signals.risk import (
    build_risk_plan,
    risk_reward_satisfied,
    room_satisfied,
)
from app.signals.scoring import score_candidate
from app.signals.settings import (
    BEARISH_TRENDS,
    BULLISH_TRENDS,
    STRATEGY_NAME,
    STRATEGY_VERSION,
    StrategySettings,
)

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class TrendPullbackV1:
    """The strategy. Stateless and pure: given a context it always returns the
    same decision, which is what makes the reproducibility test meaningful."""

    settings: StrategySettings
    name: str = STRATEGY_NAME
    version: str = STRATEGY_VERSION

    # -- public API --------------------------------------------------------
    def evaluate(self, context: MarketContext) -> SignalDecision:
        """Evaluate both directions and return the final decision."""
        long_evaluation = self.evaluate_direction(context, DIRECTION_LONG)
        short_evaluation = self.evaluate_direction(context, DIRECTION_SHORT)

        chosen, alternate = self._choose(long_evaluation, short_evaluation, context)

        signal_type = SIGNAL_WAIT
        if chosen.hard_requirements_met and chosen.score >= self.settings.min_signal_score:
            if chosen.direction == DIRECTION_LONG:
                signal_type = SIGNAL_BUY
            elif chosen.direction == DIRECTION_SHORT:
                signal_type = SIGNAL_SELL

        explanation = render_explanation(
            context, chosen, alternate, signal_type, self.settings
        )
        snapshot = build_snapshot(context, chosen, alternate, self.settings)

        decision = SignalDecision(
            symbol=context.symbol,
            timeframe=context.signal_timeframe,
            signal_type=signal_type,
            score=chosen.score,
            candle_timestamp=context.candle_timestamp,
            generated_at=context.generated_at,
            strategy_name=self.name,
            strategy_version=self.version,
            direction=chosen.direction,
            evaluation=chosen,
            alternate=alternate,
            blocked=bool(context.problems),
            explanation_lines=explanation,
            context_snapshot=snapshot,
        )
        logger.info(
            "%s %s %s: %s score=%d/100 (%s)",
            context.symbol,
            context.signal_timeframe,
            context.candle_timestamp.strftime("%Y-%m-%d %H:%M"),
            signal_type,
            decision.score,
            "hard requirements met" if chosen.hard_requirements_met else "hard requirements unmet",
        )
        return decision

    def evaluate_direction(self, context: MarketContext, direction: str) -> CandidateEvaluation:
        """Evaluate one direction completely."""
        plan = build_risk_plan(
            direction=direction,
            entry=context.price,
            atr=context.entry.snapshot.atr,
            settings=self.settings,
            levels=context.entry.levels,
        )
        checks = self._checks(context, direction, plan)
        breakdown = score_candidate(context, direction, plan, self.settings)
        warnings = self._warnings(context, direction)
        return CandidateEvaluation(
            direction=direction,
            checks=checks,
            breakdown=breakdown,
            plan=plan,
            warnings=warnings,
        )

    # -- hard requirements -------------------------------------------------
    def _checks(
        self, context: MarketContext, direction: str, plan: RiskPlan
    ) -> tuple[Check, ...]:
        """Build every condition, in a stable order, for one direction."""
        checks: list[Check] = []
        long_side = direction == DIRECTION_LONG
        side = "above" if long_side else "below"
        wanted = "bullish" if long_side else "bearish"

        # 1. Data sufficiency. Everything below is meaningless without it.
        if context.problems:
            checks.append(
                Check(
                    "data_sufficiency",
                    ok=False,
                    hard=True,
                    detail="incomplete history: " + "; ".join(context.problems),
                )
            )
        else:
            checks.append(
                Check(
                    "data_sufficiency",
                    ok=True,
                    hard=True,
                    detail="every analysed timeframe has enough closed candles",
                )
            )

        # 2/3. Higher-timeframe agreement (requirement 18/20/21).
        for position, label in ((0, "highest"), (1, "intermediate")):
            if position >= len(self.settings.context_timeframes):
                continue
            timeframe = self.settings.context_timeframes[position]
            analysis = context.by_timeframe(timeframe)
            checks.append(self._alignment_check(timeframe, analysis, direction, wanted, label))

        # 4. Entry timeframe: price must be on the trend side of EMA_slow.
        entry = context.entry
        ema_slow = entry.snapshot.ema_slow
        if ema_slow is None:
            checks.append(
                Check(
                    "entry_price_side",
                    ok=False,
                    hard=True,
                    detail=f"{entry.timeframe}: EMA_slow unavailable, cannot confirm the {side} side",
                )
            )
        else:
            ok = (entry.snapshot.close > ema_slow) if long_side else (entry.snapshot.close < ema_slow)
            checks.append(
                Check(
                    "entry_price_side",
                    ok=ok,
                    hard=True,
                    detail=(
                        f"{entry.timeframe} close {entry.snapshot.close:.5f} is {side} "
                        f"EMA_slow {ema_slow:.5f}"
                        + ("" if ok else " - wrong side for this direction")
                    ),
                )
            )

        # 5. Momentum must not be severely opposed (requirement 20/21).
        momentum = entry.momentum
        if not momentum.available:
            checks.append(
                Check(
                    "momentum_direction",
                    ok=False,
                    hard=True,
                    detail=f"momentum unavailable ({momentum.reason})",
                )
            )
        else:
            severely_opposed = momentum.severely_bearish if long_side else momentum.severely_bullish
            checks.append(
                Check(
                    "momentum_direction",
                    ok=not severely_opposed,
                    hard=True,
                    detail=(
                        f"RSI {momentum.rsi:.1f}, MACD histogram {momentum.macd_histogram:+.5f} - "
                        + (
                            f"severely against a {direction.lower()} entry"
                            if severely_opposed
                            else f"not severely opposed to a {direction.lower()} entry"
                        )
                    ),
                )
            )

        # 6. Structure must not oppose the direction (requirement 20/21).
        structure = entry.structure
        opposing_structure = STRUCTURE_BEARISH if long_side else "bullish"
        if not structure.available:
            checks.append(
                Check(
                    "market_structure",
                    ok=False,
                    hard=True,
                    detail=f"structure unavailable ({structure.reason})",
                )
            )
        else:
            ok = structure.label != opposing_structure
            checks.append(
                Check(
                    "market_structure",
                    ok=ok,
                    hard=True,
                    detail=(
                        f"{structure.describe()}"
                        + ("" if ok else " - structure directly opposes this direction")
                    ),
                )
            )

        # 7. ATR is required for an ATR-scaled stop (requirement 26). A zero ATR
        #    (a market with no range) is just as unusable as a missing one, so the
        #    check requires a strictly positive value rather than merely "not None".
        atr_value = entry.snapshot.atr
        atr_usable = atr_value is not None and atr_value > 0
        checks.append(
            Check(
                "atr_available",
                ok=atr_usable,
                hard=True,
                detail=(
                    f"ATR = {atr_value:.5f} ({entry.snapshot.atr_percent:.3f}% of price)"
                    if atr_usable
                    else (
                        "ATR is exactly zero (a market with no range), so no "
                        "volatility-scaled stop can be placed"
                        if atr_value is not None
                        else "ATR unavailable, cannot place a volatility-scaled stop"
                    )
                ),
            )
        )

        # 8. Risk/reward (requirement 27/28).
        if not plan.valid:
            checks.append(
                Check("risk_reward", ok=False, hard=True, detail=f"no valid plan: {plan.reason}")
            )
        else:
            ok = risk_reward_satisfied(plan, self.settings)
            checks.append(
                Check(
                    "risk_reward",
                    ok=ok,
                    hard=True,
                    detail=(
                        f"1:{plan.risk_reward:.2f} vs minimum 1:{self.settings.min_risk_reward:.2f}"
                        + ("" if ok else " - below the configured minimum")
                    ),
                )
            )

        # 9. Room before the nearest opposing level.
        if not plan.valid:
            checks.append(
                Check("level_room", ok=False, hard=True, detail="no valid plan to measure room with")
            )
        else:
            ok = room_satisfied(plan, self.settings)
            opposing = "resistance" if long_side else "support"
            if plan.room_r is None:
                detail = f"no confirmed {opposing} before the target"
            else:
                detail = (
                    f"{plan.room_r:.2f}R before the nearest {opposing} "
                    f"(minimum {self.settings.min_level_room_r:.2f}R)"
                    + ("" if ok else " - the level is too close to the target")
                )
            checks.append(Check("level_room", ok=ok, hard=True, detail=detail))

        # 10. The entry bar's stored values must be known to be complete.
        #
        #     A bar can be captured by a sync while it is still forming, leaving a
        #     partial high/low/close that wall-clock logic alone would treat as
        #     closed. Acting on that silently corrupts the analysis, so it is a
        #     veto - with the fix being "sync again", which is cheap and explicit.
        final = context.entry_bar_is_final
        if final is True:
            detail = (
                f"{context.signal_timeframe} bar {context.candle_timestamp:%Y-%m-%d %H:%M} "
                f"was fetched after it closed "
                f"({context.last_sync_completed_at:%Y-%m-%d %H:%M} >= "
                f"{context.entry_bar_closed_at:%Y-%m-%d %H:%M})"
            )
        elif final is False:
            detail = (
                f"the {context.signal_timeframe} bar closing "
                f"{context.entry_bar_closed_at:%Y-%m-%d %H:%M} was last fetched at "
                f"{context.last_sync_completed_at:%Y-%m-%d %H:%M}, before it closed, "
                "so its high/low/close may be partial. Re-run 'python main.py "
                "sync-history' to refresh the bar."
            )
        else:
            detail = (
                "no sync record for this symbol/timeframe, so the entry bar's "
                "completeness cannot be confirmed"
            )
        checks.append(
            Check("entry_bar_is_final", ok=final is not False, hard=True, detail=detail)
        )

        # 11. Optional spread cap (requirement 29).
        if self.settings.max_spread_points is None:
            checks.append(
                Check(
                    "spread",
                    ok=True,
                    hard=False,
                    detail="no MAX_SPREAD_POINTS configured, spread filter inactive",
                )
            )
        else:
            spread = context.spread_points
            if spread is None:
                checks.append(
                    Check(
                        "spread",
                        ok=False,
                        hard=True,
                        detail="spread unavailable but a maximum is configured",
                    )
                )
            else:
                ok = spread <= self.settings.max_spread_points
                checks.append(
                    Check(
                        "spread",
                        ok=ok,
                        hard=True,
                        detail=(
                            f"{spread:.1f} points vs maximum {self.settings.max_spread_points:.1f}"
                            + ("" if ok else " - spread too high")
                        ),
                    )
                )

        return tuple(checks)

    def _alignment_check(
        self,
        timeframe: str,
        analysis: TimeframeAnalysis | None,
        direction: str,
        wanted: str,
        label: str,
    ) -> Check:
        """One higher-timeframe agreement check."""
        if analysis is None:
            return Check(
                f"{label}_timeframe_trend",
                ok=False,
                hard=True,
                detail=f"{timeframe}: no data available",
            )
        trend = analysis.trend.label
        if trend is None:
            return Check(
                f"{label}_timeframe_trend",
                ok=False,
                hard=True,
                detail=f"{timeframe}: trend not determinable ({analysis.trend.reason})",
            )
        aligned = (trend in BULLISH_TRENDS) if direction == DIRECTION_LONG else (trend in BEARISH_TRENDS)
        return Check(
            f"{label}_timeframe_trend",
            ok=aligned,
            hard=True,
            detail=(
                f"{timeframe} {trend} (EMA stack {analysis.snapshot.ema_stack})"
                + ("" if aligned else f" - requires {wanted} for a {direction.lower()} entry")
            ),
        )

    # -- warnings ----------------------------------------------------------
    def _warnings(self, context: MarketContext, direction: str) -> tuple[str, ...]:
        """Context worth showing the user even though it does not decide anything.

        Requirement 15 lives here: an extreme RSI is reported as a warning and
        never converts itself into a reversal signal.
        """
        warnings: list[str] = []
        entry = context.entry
        momentum = entry.momentum

        if momentum.rsi_extreme == "overbought":
            warnings.append(
                f"RSI {momentum.rsi:.1f} is overbought - momentum can persist; this is context, not a reversal signal"
            )
        elif momentum.rsi_extreme == "oversold":
            warnings.append(
                f"RSI {momentum.rsi:.1f} is oversold - momentum can persist; this is context, not a reversal signal"
            )

        if entry.volatility.regime == VOLATILITY_HIGH:
            warnings.append(
                f"{context.symbol} volatility elevated (ATR {entry.volatility.atr_percent:.3f}% of price)"
            )
        elif entry.volatility.regime == VOLATILITY_LOW:
            warnings.append(
                f"{context.symbol} volatility is quiet (ATR {entry.volatility.atr_percent:.3f}% of price) - pullbacks may not travel"
            )

        bos = entry.structure.bos
        aligned_bos = BOS_BULLISH if direction == DIRECTION_LONG else BOS_BEARISH
        if bos is not None and bos != aligned_bos:
            warnings.append(
                f"{entry.timeframe} shows a {bos} break of structure, against a {direction.lower()} entry"
            )

        if not entry.levels.has_support_below and direction == DIRECTION_LONG:
            warnings.append("no confirmed support below the entry to lean on")
        if not entry.levels.has_resistance_above and direction == DIRECTION_SHORT:
            warnings.append("no confirmed resistance above the entry to lean on")

        # Tick volume lives on the snapshot, not on the momentum analysis: it is
        # market activity, not a directional indicator.
        volume_ratio = entry.snapshot.volume_ratio
        if volume_ratio is not None and volume_ratio < 0.5:
            warnings.append(
                f"tick volume is {volume_ratio:.2f}x its recent average - thin participation"
            )

        # Unknown completeness is reported but does not veto: refusing to analyse
        # every database without sync records would be worse than saying so.
        if context.entry_bar_is_final is None:
            warnings.append(
                "the entry bar's completeness could not be confirmed (no sync record for "
                "this symbol/timeframe), so its high/low/close may be partial"
            )

        return tuple(warnings)

    # -- selection ---------------------------------------------------------
    @staticmethod
    def _choose(
        long_evaluation: CandidateEvaluation,
        short_evaluation: CandidateEvaluation,
        context: MarketContext,
    ) -> tuple[CandidateEvaluation, CandidateEvaluation]:
        """Pick the direction to report, and the runner-up for transparency.

        A direction that satisfies every hard requirement wins outright. If
        neither does, the one that satisfied more of them is reported, because
        that is the more informative WAIT. Ties are broken by the highest
        timeframe's direction, then in favour of the long side - a documented
        tie-break rather than an accident of ordering.
        """
        long_ok = long_evaluation.hard_requirements_met
        short_ok = short_evaluation.hard_requirements_met

        if long_ok and not short_ok:
            return long_evaluation, short_evaluation
        if short_ok and not long_ok:
            return short_evaluation, long_evaluation
        if long_ok and short_ok:  # pragma: no cover - mutually exclusive by design
            pair = (long_evaluation, short_evaluation)
            return pair if long_evaluation.score >= short_evaluation.score else pair[::-1]

        long_passed = len(long_evaluation.hard_checks) - len(long_evaluation.failed_hard_checks)
        short_passed = len(short_evaluation.hard_checks) - len(short_evaluation.failed_hard_checks)

        if long_passed > short_passed:
            return long_evaluation, short_evaluation
        if short_passed > long_passed:
            return short_evaluation, long_evaluation

        higher = context.contexts[0] if context.contexts else None
        label = None if higher is None else higher.trend.label
        if label in BEARISH_TRENDS:
            return short_evaluation, long_evaluation
        return long_evaluation, short_evaluation


def evaluate_market(context: MarketContext, settings: StrategySettings) -> SignalDecision:
    """Convenience wrapper so callers do not have to construct the strategy."""
    return TrendPullbackV1(settings=settings).evaluate(context)


__all__ = ["TrendPullbackV1", "evaluate_market"]
