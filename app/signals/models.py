"""Data structures produced by the signal engine.

Kept free of database and pandas imports so the decision objects can be built,
compared and asserted on in tests without any infrastructure.

The vocabulary here is deliberately plain: a signal is a *BUY/SELL/WAIT
decision with a 0-100 score*, never a probability, an expected return or a
confidence percentage. ``score`` grades how completely the configured conditions
were met; it says nothing about the likelihood of profit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping

#: Signal types. ``WAIT`` is a first-class outcome, not a failure - it is the
#: correct answer whenever the conditions are not met (requirement 24).
SIGNAL_BUY = "BUY"
SIGNAL_SELL = "SELL"
SIGNAL_WAIT = "WAIT"

SIGNAL_TYPES: tuple[str, ...] = (SIGNAL_BUY, SIGNAL_SELL, SIGNAL_WAIT)

#: Direction a candidate setup would trade.
DIRECTION_LONG = "LONG"
DIRECTION_SHORT = "SHORT"

DIRECTIONS: tuple[str, ...] = (DIRECTION_LONG, DIRECTION_SHORT)

#: Lifecycle status. Phase 2 only ever writes ``GENERATED``; the rest exist so
#: Phase 3 can track an outcome without a schema change (requirement 33).
STATUS_GENERATED = "GENERATED"
STATUS_TRACKING = "TRACKING"
STATUS_COMPLETED = "COMPLETED"
STATUS_EXPIRED = "EXPIRED"

SIGNAL_STATUSES: tuple[str, ...] = (
    STATUS_GENERATED,
    STATUS_TRACKING,
    STATUS_COMPLETED,
    STATUS_EXPIRED,
)


@dataclass(frozen=True, slots=True)
class Check:
    """One condition that was evaluated, with the values that decided it.

    ``hard`` marks the conditions that can veto a signal outright; the rest only
    affect the score. Every ``detail`` string is built from the actual calculated
    numbers - nothing in an explanation is templated prose (requirement 30).
    """

    name: str
    ok: bool
    detail: str
    hard: bool = False

    def render(self) -> str:
        mark = "✓" if self.ok else "✗"
        return f"{mark} {self.detail}"


@dataclass(frozen=True, slots=True)
class ScoreComponent:
    """One weighted contribution to the 0-100 score."""

    name: str
    weight: float
    #: How well this component was satisfied, 0.0 - 1.0.
    fraction: float
    detail: str

    @property
    def points(self) -> float:
        return self.weight * self.fraction

    def render(self) -> str:
        return f"{self.name}: {self.points:.1f}/{self.weight:.0f} - {self.detail}"


@dataclass(frozen=True, slots=True)
class ScoreBreakdown:
    """The complete, reproducible scoring result."""

    components: tuple[ScoreComponent, ...]
    #: Sum of the configured weights (nominally 100).
    max_points: float
    #: Final score normalised to 0-100 and rounded to an integer.
    total: int

    def as_dict(self) -> dict[str, float]:
        return {component.name: round(component.points, 2) for component in self.components}

    def render(self) -> list[str]:
        return [component.render() for component in self.components]


@dataclass(frozen=True, slots=True)
class RiskPlan:
    """Reference entry, stop and target for a candidate direction."""

    direction: str
    #: Close of the signal candle. A reference, not a promised fill.
    reference_entry: float
    stop_loss: float
    take_profit: float
    risk: float
    reward: float
    risk_reward: float
    atr: float
    stop_distance_atr: float
    #: Room to the nearest opposing confirmed level, in R multiples. ``None``
    #: when there is no opposing level (clear air).
    room_r: float | None
    valid: bool
    reason: str | None = None

    def describe(self) -> list[str]:
        digits = 5
        lines = [
            f"reference entry {self.reference_entry:.{digits}f}",
            f"stop {self.stop_loss:.{digits}f} ({self.stop_distance_atr:.2f} ATR = {self.risk:.{digits}f})",
            f"target {self.take_profit:.{digits}f} (R:R 1:{self.risk_reward:.2f})",
        ]
        if self.room_r is not None:
            lines.append(f"room to nearest opposing level: {self.room_r:.2f}R")
        return lines


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    """The engine's full assessment of one direction."""

    direction: str
    checks: tuple[Check, ...]
    breakdown: ScoreBreakdown
    plan: RiskPlan | None
    warnings: tuple[str, ...] = ()

    @property
    def hard_checks(self) -> tuple[Check, ...]:
        return tuple(check for check in self.checks if check.hard)

    @property
    def failed_hard_checks(self) -> tuple[Check, ...]:
        return tuple(check for check in self.hard_checks if not check.ok)

    @property
    def problems(self) -> tuple[Check, ...]:
        return tuple(check for check in self.checks if not check.ok)

    @property
    def hard_requirements_met(self) -> bool:
        return not self.failed_hard_checks

    @property
    def score(self) -> int:
        return self.breakdown.total


@dataclass(frozen=True, slots=True)
class SignalDecision:
    """The final decision, ready to be explained and persisted."""

    symbol: str
    timeframe: str
    signal_type: str
    #: The chosen candidate direction's 0-100 score. This is NOT "the score of
    #: the trade" and, importantly, it is not reset to 0 for ``WAIT``: it grades
    #: how completely the assessed direction met the configured conditions, while
    #: ``signal_type`` is decided by those conditions AND the threshold. A
    #: ``WAIT`` with a high score therefore means "a good-looking setup that
    #: failed a hard requirement" - the explanation names which one.
    score: int
    candle_timestamp: datetime
    generated_at: datetime
    strategy_name: str
    strategy_version: str
    #: The direction that was assessed (``None`` only when no data was usable).
    direction: str | None
    evaluation: CandidateEvaluation | None
    #: Other direction's summary, for transparency in the explanation.
    alternate: CandidateEvaluation | None = None
    blocked: bool = False
    explanation_lines: tuple[str, ...] = ()
    context_snapshot: Mapping[str, Any] = field(default_factory=dict)

    @property
    def plan(self) -> RiskPlan | None:
        return None if self.evaluation is None else self.evaluation.plan

    @property
    def is_actionable(self) -> bool:
        return self.signal_type in (SIGNAL_BUY, SIGNAL_SELL)

    def explanation_text(self) -> str:
        """The explanation as stored in the database (one newline-joined block)."""
        return "\n".join(self.explanation_lines)


__all__ = [
    "Check",
    "CandidateEvaluation",
    "DIRECTION_LONG",
    "DIRECTION_SHORT",
    "DIRECTIONS",
    "RiskPlan",
    "SIGNAL_BUY",
    "SIGNAL_SELL",
    "SIGNAL_STATUSES",
    "SIGNAL_TYPES",
    "SIGNAL_WAIT",
    "STATUS_COMPLETED",
    "STATUS_EXPIRED",
    "STATUS_GENERATED",
    "STATUS_TRACKING",
    "ScoreBreakdown",
    "ScoreComponent",
    "SignalDecision",
]
