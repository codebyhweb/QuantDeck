"""Historical performance memory and small-sample protected statistics (Sections 11 & 12).

Calculates point-in-time rolling performance statistics:
- Win rate with Wilson score 95% confidence intervals.
- Average and median R-multiple.
- Expectancy and profit factor (safe for zero losses).
- Longest losing streak.
- Small-sample protection (INSUFFICIENT_EVIDENCE when sample size < min_samples).
"""

from __future__ import annotations

import statistics
from typing import Iterable, Sequence

from app.learning.models import (
    EvidenceStatus,
    OutcomeStatus,
    ReliabilityStats,
    SignalOutcome,
    wilson_score_interval,
)

DEFAULT_MIN_SAMPLES = 20


def calculate_group_statistics(
    outcomes: Sequence[SignalOutcome],
    *,
    group_label: str = "ALL",
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> ReliabilityStats:
    """Compute point-in-time reliability statistics for finalized outcomes.

    Pending and open signals are strictly excluded before calculation.
    """
    finalized = [
        o for o in outcomes
        if o.status in (OutcomeStatus.WIN, OutcomeStatus.LOSS, OutcomeStatus.BREAK_EVEN, OutcomeStatus.EXPIRED)
        and o.r_multiple is not None
    ]

    total = len(finalized)
    if total == 0:
        return ReliabilityStats(
            group_label=group_label,
            sample_size=0,
            wins=0,
            losses=0,
            break_evens=0,
            win_rate=None,
            ci_lower=None,
            ci_upper=None,
            average_r=None,
            median_r=None,
            expectancy=None,
            profit_factor=None,
            longest_losing_streak=0,
            evidence_status=EvidenceStatus.INSUFFICIENT_EVIDENCE,
        )

    wins = sum(1 for o in finalized if o.status == OutcomeStatus.WIN)
    losses = sum(1 for o in finalized if o.status == OutcomeStatus.LOSS)
    break_evens = sum(1 for o in finalized if o.status in (OutcomeStatus.BREAK_EVEN, OutcomeStatus.EXPIRED))

    win_rate = wins / total
    ci_lower, ci_upper = wilson_score_interval(wins, total, confidence=0.95)

    r_values = [o.r_multiple for o in finalized if o.r_multiple is not None]
    avg_r = statistics.mean(r_values) if r_values else 0.0
    med_r = statistics.median(r_values) if r_values else 0.0

    # Expectancy: average realised R
    expectancy = avg_r

    # Profit factor: sum(positive R) / abs(sum(negative R))
    pos_r = sum(r for r in r_values if r > 0)
    neg_r = abs(sum(r for r in r_values if r < 0))

    if neg_r == 0:
        profit_factor = 999.0 if pos_r > 0 else 1.0
    else:
        profit_factor = pos_r / neg_r

    # Longest losing streak
    longest_losing_streak = 0
    current_streak = 0
    for o in finalized:
        if o.status == OutcomeStatus.LOSS:
            current_streak += 1
            if current_streak > longest_losing_streak:
                longest_losing_streak = current_streak
        else:
            current_streak = 0

    evidence_status = (
        EvidenceStatus.SUFFICIENT_EVIDENCE
        if total >= min_samples
        else EvidenceStatus.INSUFFICIENT_EVIDENCE
    )

    return ReliabilityStats(
        group_label=group_label,
        sample_size=total,
        wins=wins,
        losses=losses,
        break_evens=break_evens,
        win_rate=win_rate,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        average_r=avg_r,
        median_r=med_r,
        expectancy=expectancy,
        profit_factor=profit_factor,
        longest_losing_streak=longest_losing_streak,
        evidence_status=evidence_status,
    )
