"""Performance and concept drift monitoring (Section 25).

Monitors recent rolling signal outcomes against the historical reference window:
- Recent win rate vs historical reference win rate.
- Recent expectancy vs historical expectancy.
- Explicit states: NORMAL, WARNING, DRIFT_DETECTED, INSUFFICIENT_DATA.
- Never triggers automatic retraining without explicit chronological validation.
"""

from __future__ import annotations

import statistics
import uuid
from datetime import datetime
from typing import Sequence

from app.learning.models import (
    DriftReport,
    DriftStatus,
    OutcomeStatus,
    SignalOutcome,
)
from app.timeutils import utc_now

DEFAULT_DRIFT_WINDOW = 20
DEFAULT_MIN_SAMPLES = 10


def evaluate_drift(
    outcomes: Sequence[SignalOutcome],
    *,
    window_samples: int = DEFAULT_DRIFT_WINDOW,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    now: datetime | None = None,
) -> DriftReport:
    """Evaluate drift by comparing recent finalized outcomes against the reference baseline."""
    ts = now or utc_now()
    report_id = str(uuid.uuid4())

    finalized = [
        o for o in outcomes
        if o.status in (OutcomeStatus.WIN, OutcomeStatus.LOSS, OutcomeStatus.BREAK_EVEN, OutcomeStatus.EXPIRED)
        and o.r_multiple is not None
    ]
    # Ensure chronological order by exit timestamp or evaluated_at
    finalized.sort(key=lambda o: o.exit_timestamp or o.evaluated_at)

    total = len(finalized)
    if total < (min_samples * 2):
        return DriftReport(
            report_uuid=report_id,
            status=DriftStatus.INSUFFICIENT_DATA,
            window_samples=min(total, window_samples),
            reference_samples=max(0, total - window_samples),
            recent_win_rate=None,
            reference_win_rate=None,
            win_rate_delta=None,
            recent_expectancy=None,
            reference_expectancy=None,
            expectancy_delta=None,
            metrics={"total_finalized": total, "required": min_samples * 2},
            summary=f"Insufficient finalized data for drift monitoring ({total}/{min_samples * 2} required).",
            created_at=ts,
        )

    recent_slice = finalized[-window_samples:]
    reference_slice = finalized[:-window_samples]

    n_recent = len(recent_slice)
    n_ref = len(reference_slice)

    recent_wins = sum(1 for o in recent_slice if o.status == OutcomeStatus.WIN)
    ref_wins = sum(1 for o in reference_slice if o.status == OutcomeStatus.WIN)

    recent_win_rate = recent_wins / n_recent if n_recent > 0 else 0.0
    ref_win_rate = ref_wins / n_ref if n_ref > 0 else 0.0
    win_rate_delta = recent_win_rate - ref_win_rate

    recent_r = [o.r_multiple for o in recent_slice if o.r_multiple is not None]
    ref_r = [o.r_multiple for o in reference_slice if o.r_multiple is not None]

    recent_exp = float(statistics.mean(recent_r)) if recent_r else 0.0
    ref_exp = float(statistics.mean(ref_r)) if ref_r else 0.0
    exp_delta = recent_exp - ref_exp

    # Evaluate drift severity
    status = DriftStatus.NORMAL
    summary_parts = []

    if win_rate_delta < -0.20 and exp_delta < -0.5:
        status = DriftStatus.DRIFT_DETECTED
        summary_parts.append(
            f"Severe degradation detected: Win rate dropped by {abs(win_rate_delta)*100:.1f}%, "
            f"expectancy dropped by {abs(exp_delta):.2f}R."
        )
    elif win_rate_delta < -0.10 or exp_delta < -0.25:
        status = DriftStatus.WARNING
        summary_parts.append(
            f"Performance moderation observed: Win rate delta {win_rate_delta*100:+.1f}%, "
            f"expectancy delta {exp_delta:+.2f}R."
        )
    else:
        status = DriftStatus.NORMAL
        summary_parts.append(
            f"Performance stable: Recent win rate {recent_win_rate*100:.1f}% vs "
            f"ref {ref_win_rate*100:.1f}%, expectancy {recent_exp:+.2f}R vs ref {ref_exp:+.2f}R."
        )

    summary = " ".join(summary_parts)

    return DriftReport(
        report_uuid=report_id,
        status=status,
        window_samples=n_recent,
        reference_samples=n_ref,
        recent_win_rate=recent_win_rate,
        reference_win_rate=ref_win_rate,
        win_rate_delta=win_rate_delta,
        recent_expectancy=recent_exp,
        reference_expectancy=ref_exp,
        expectancy_delta=exp_delta,
        metrics={
            "recent_count": n_recent,
            "reference_count": n_ref,
            "recent_wins": recent_wins,
            "reference_wins": ref_wins,
        },
        summary=summary,
        created_at=ts,
    )
