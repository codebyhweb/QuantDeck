"""Chronological walk-forward validation and baseline comparison (Sections 16, 17 & 18).

Guarantees:
- Pure chronological evaluation order; never random shuffles.
- Embargo/purge between training and evaluation windows to eliminate overlapping outcome leakage.
- Direct out-of-sample comparison against the naive baseline (historical base rate).
- Explicit acceptance gating before candidate model promotion.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Sequence

import numpy as np

from app.learning.features import FEATURE_NAMES, features_to_vector
from app.learning.model import StatisticalCalibrator
from app.learning.models import (
    OutcomeStatus,
    SignalOutcome,
    SignalSnapshot,
    ValidationFoldResult,
)


@dataclass(frozen=True, slots=True)
class ValidationDataset:
    """Paired chronological signal snapshots and finalized outcomes."""

    snapshots: tuple[SignalSnapshot, ...]
    outcomes: tuple[SignalOutcome, ...]

    def __post_init__(self) -> None:
        if len(self.snapshots) != len(self.outcomes):
            raise ValueError(
                f"Dataset length mismatch: {len(self.snapshots)} snapshots vs {len(self.outcomes)} outcomes"
            )


def build_validation_dataset(
    snapshots: Sequence[SignalSnapshot],
    outcomes: Sequence[SignalOutcome],
) -> ValidationDataset:
    """Pair snapshots and outcomes, sorted strictly chronologically by candle timestamp."""
    outcome_map = {o.signal_uuid: o for o in outcomes}
    paired: list[tuple[SignalSnapshot, SignalOutcome]] = []

    for s in snapshots:
        o = outcome_map.get(s.signal_uuid)
        if o is not None and o.status in (OutcomeStatus.WIN, OutcomeStatus.LOSS):
            paired.append((s, o))

    # Sort strictly by decision candle timestamp
    paired.sort(key=lambda pair: pair[0].candle_timestamp)
    return ValidationDataset(
        snapshots=tuple(p[0] for p in paired),
        outcomes=tuple(p[1] for p in paired),
    )


def run_chronological_walk_forward(
    dataset: ValidationDataset,
    *,
    num_folds: int = 3,
    min_train_samples: int = 20,
    min_val_samples: int = 10,
    embargo_bars: int = 24,
) -> tuple[bool, list[ValidationFoldResult], list[str]]:
    """Run chronological walk-forward validation across the dataset.

    Returns:
        (passed, fold_results, summary_reasons)
    """
    n_total = len(dataset.snapshots)
    reasons: list[str] = []

    if n_total < (min_train_samples + min_val_samples):
        reasons.append(
            f"Insufficient observations for validation: {n_total} available, "
            f"need at least {min_train_samples + min_val_samples}"
        )
        return False, [], reasons

    # Build matrix representation
    x_matrix = np.array(
        [features_to_vector(s.features, FEATURE_NAMES) for s in dataset.snapshots],
        dtype=np.float64,
    )
    y_vector = np.array(
        [1.0 if o.status == OutcomeStatus.WIN else 0.0 for o in dataset.outcomes],
        dtype=np.float64,
    )
    timestamps = [s.candle_timestamp for s in dataset.snapshots]

    # Calculate fold split points (expanding window)
    fold_size = max(min_val_samples, (n_total - min_train_samples) // num_folds)
    fold_results: list[ValidationFoldResult] = []

    for fold_idx in range(num_folds):
        train_end_idx = min_train_samples + fold_idx * fold_size
        val_end_idx = min(n_total, train_end_idx + fold_size)

        if train_end_idx >= n_total or (val_end_idx - train_end_idx) < min_val_samples:
            break

        # Apply embargo: ensure training outcomes do not overlap into validation
        # By filtering train set to decisions where exit occurred before val_start
        val_start_time = timestamps[train_end_idx]

        train_indices: list[int] = []
        for i in range(train_end_idx):
            outcome = dataset.outcomes[i]
            if outcome.exit_timestamp is None or outcome.exit_timestamp <= val_start_time:
                train_indices.append(i)

        if len(train_indices) < 5:
            # Not enough non-overlapping training samples
            continue

        x_train = x_matrix[train_indices]
        y_train = y_vector[train_indices]
        x_val = x_matrix[train_end_idx:val_end_idx]
        y_val = y_vector[train_end_idx:val_end_idx]

        # Fit calibrator strictly on training data
        calibrator = StatisticalCalibrator.fit(x_train, y_train, feature_names=FEATURE_NAMES)

        # Baseline: constant prediction of historical training base rate
        base_rate = float(np.mean(y_train))
        baseline_brier = float(np.mean((base_rate - y_val) ** 2))

        # Evaluate candidate model on out-of-sample validation data
        metrics = calibrator.evaluate(x_val, y_val)
        cand_brier = metrics["brier_score"]

        # Win rate and expectancy on validation slice
        val_outcomes = dataset.outcomes[train_end_idx:val_end_idx]
        r_vals = [o.r_multiple for o in val_outcomes if o.r_multiple is not None]
        exp_r = float(np.mean(r_vals)) if r_vals else 0.0
        val_win_rate = float(np.mean(y_val))

        # Fold passes if candidate Brier score does not degrade significantly vs baseline
        fold_passed = cand_brier <= (baseline_brier + 0.02)
        fold_reasons = []
        if not fold_passed:
            fold_reasons.append(
                f"Candidate Brier ({cand_brier:.4f}) worse than baseline ({baseline_brier:.4f})"
            )

        fold_results.append(
            ValidationFoldResult(
                fold_index=fold_idx + 1,
                train_start=timestamps[train_indices[0]],
                train_end=timestamps[train_indices[-1]],
                val_start=val_start_time,
                val_end=timestamps[val_end_idx - 1],
                train_samples=len(train_indices),
                val_samples=len(x_val),
                brier_score=cand_brier,
                baseline_brier_score=baseline_brier,
                log_loss=metrics["log_loss"],
                accuracy=metrics["accuracy"],
                win_rate=val_win_rate,
                expectancy_r=exp_r,
                passed=fold_passed,
                reasons=tuple(fold_reasons),
            )
        )

    if not fold_results:
        reasons.append("Walk-forward could not construct any valid evaluation folds.")
        return False, [], reasons

    # Overall validation pass: average candidate Brier score <= average baseline Brier score
    avg_cand_brier = float(np.mean([f.brier_score for f in fold_results]))
    avg_base_brier = float(np.mean([f.baseline_brier_score for f in fold_results]))

    overall_passed = avg_cand_brier <= avg_base_brier
    if overall_passed:
        reasons.append(
            f"Validation passed: Candidate mean Brier ({avg_cand_brier:.4f}) "
            f"outperformed baseline ({avg_base_brier:.4f}) across {len(fold_results)} folds."
        )
    else:
        reasons.append(
            f"Validation failed: Candidate mean Brier ({avg_cand_brier:.4f}) "
            f"did not beat baseline ({avg_base_brier:.4f})."
        )

    return overall_passed, fold_results, reasons
