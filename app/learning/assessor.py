"""Adaptive signal assessment layer (Sections 5 & 23).

Wraps the immutable Phase 2 baseline decision with an empirical evaluation of
historical reliability:
- NEVER silently alters or rewrites the baseline BUY/SELL/WAIT decision or score.
- Distinguishes deterministic strategy scores (0-100) from calibrated empirical probabilities.
- Reports sample sizes and Wilson score confidence intervals.
- Detects and flags Out-Of-Distribution (OOD) feature states.
"""

from __future__ import annotations

from typing import Sequence

from app.learning.features import (
    FEATURE_NAMES,
    extract_from_decision,
    features_to_vector,
)
from app.learning.model import StatisticalCalibrator
from app.learning.models import (
    EvidenceStatus,
    LearnedAssessment,
    MarketRegime,
    ModelMetadata,
    ReliabilityStats,
)
from app.signals.models import SignalDecision


class AdaptiveSignalAssessor:
    """Evaluates Phase 2 decisions against the active learning model and historical evidence."""

    def __init__(
        self,
        active_model: ModelMetadata | None = None,
        calibrator: StatisticalCalibrator | None = None,
        min_samples: int = 20,
    ) -> None:
        self.active_model = active_model
        self.calibrator = calibrator
        self.min_samples = min_samples

    def assess_decision(
        self,
        decision: SignalDecision,
        signal_uuid: str,
        historical_stats: ReliabilityStats | None = None,
    ) -> LearnedAssessment:
        """Produce an evidence-based assessment for the baseline decision."""
        snapshot = extract_from_decision(decision, signal_uuid, historical_stats)
        regime = snapshot.regime

        notes: list[str] = []
        is_ood = False
        est_prob: float | None = None
        model_version: str | None = None

        # Base sample size and confidence intervals from historical stats
        sample_size = historical_stats.sample_size if historical_stats else 0
        ci_lower = historical_stats.ci_lower if historical_stats else None
        ci_upper = historical_stats.ci_upper if historical_stats else None

        if historical_stats and historical_stats.sample_size > 0:
            notes.append(
                f"Historical baseline ({historical_stats.group_label}): "
                f"{historical_stats.wins} wins / {historical_stats.sample_size} signals "
                f"({(historical_stats.win_rate or 0)*100:.1f}%), "
                f"Expectancy: {historical_stats.expectancy:+.2f}R."
            )
            if historical_stats.ci_lower is not None and historical_stats.ci_upper is not None:
                notes.append(
                    f"95% Binomial Wilson CI: [{historical_stats.ci_lower*100:.1f}%, {historical_stats.ci_upper*100:.1f}%]."
                )

        # Evaluate model calibration if active
        if self.calibrator is not None and self.active_model is not None:
            model_version = self.active_model.model_version
            vec = features_to_vector(snapshot.features, FEATURE_NAMES)

            # Check Out-of-Distribution
            is_ood, ood_reasons = self.calibrator.ood_bounds.is_out_of_distribution(vec)
            if is_ood:
                notes.append(f"OUT-OF-DISTRIBUTION warning: {'; '.join(ood_reasons[:2])}")
                evidence_status = EvidenceStatus.OUT_OF_DISTRIBUTION
            elif sample_size < self.min_samples:
                notes.append(
                    f"Sample size ({sample_size}) below minimum evidence threshold ({self.min_samples})."
                )
                evidence_status = EvidenceStatus.INSUFFICIENT_EVIDENCE
            else:
                prob = self.calibrator.predict_probability(vec)
                est_prob = round(prob, 4)
                notes.append(f"Calibrated historical success probability: {est_prob*100:.1f}%.")
                evidence_status = EvidenceStatus.SUFFICIENT_EVIDENCE
        else:
            evidence_status = (
                EvidenceStatus.SUFFICIENT_EVIDENCE
                if sample_size >= self.min_samples
                else (
                    EvidenceStatus.INSUFFICIENT_EVIDENCE
                    if sample_size > 0
                    else EvidenceStatus.MODEL_UNAVAILABLE
                )
            )
            notes.append("No active statistical learning model deployed. Baseline metrics reported.")

        return LearnedAssessment(
            signal_uuid=signal_uuid,
            symbol=decision.symbol,
            timeframe=decision.timeframe,
            baseline_signal=decision.signal_type,
            baseline_score=decision.score,
            baseline_direction=decision.direction,
            regime=regime,
            evidence_status=evidence_status,
            estimated_probability=est_prob,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            sample_size=sample_size,
            model_version=model_version,
            reliability_notes=tuple(notes),
            out_of_distribution=is_ood,
        )
