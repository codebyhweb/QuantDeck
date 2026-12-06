"""Model lifecycle, promotion gating, versioning, and rollback (Sections 19, 20 & 21).

Enforces:
- Strict promotion gates (must be VALIDATED, artifact verified, sample requirements met).
- Atomic transition: promoting a model retires the previously active model.
- Safe rollback to any previously validated/retired model version.
- Preserves full audit history across all state transitions.
"""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

from app.learning.model import StatisticalCalibrator
from app.learning.models import ModelMetadata, ModelStatus
from app.timeutils import utc_now


class ModelLifecycleManager:
    """Manages state transitions and promotion validation for learning models."""

    @staticmethod
    def validate_candidate_for_promotion(
        model: ModelMetadata,
        min_validation_samples: int = 10,
    ) -> tuple[bool, str]:
        """Verify whether a candidate model satisfies all promotion criteria."""
        if model.status not in (ModelStatus.VALIDATED, ModelStatus.RETIRED):
            return (
                False,
                f"Model {model.model_uuid} cannot be promoted from state '{model.status.value}'. "
                f"Must be VALIDATED first.",
            )

        if model.validation_samples < min_validation_samples:
            return (
                False,
                f"Validation sample count ({model.validation_samples}) below "
                f"minimum requirement ({min_validation_samples}).",
            )

        cand_brier = model.metrics.get("val_candidate_brier")
        base_brier = model.metrics.get("val_baseline_brier")
        if cand_brier is not None and base_brier is not None and cand_brier > base_brier:
            return (
                False,
                f"Candidate Brier score ({cand_brier:.4f}) is worse than baseline ({base_brier:.4f}).",
            )

        # Verify artifact integrity
        try:
            calibrator = StatisticalCalibrator.load(model.artifact_path)
            if len(calibrator.weights) == 0:
                return False, "Model artifact contains empty weights."
        except Exception as e:
            return False, f"Failed to load or verify model artifact: {e}"

        return True, "Model satisfies all promotion criteria."

    @staticmethod
    def promote_model(
        candidate: ModelMetadata,
        current_active: ModelMetadata | None,
        now: datetime | None = None,
    ) -> tuple[ModelMetadata, ModelMetadata | None]:
        """Promote candidate to ACTIVE and retire previous active model."""
        ts = now or utc_now()
        promoted = ModelMetadata(
            model_uuid=candidate.model_uuid,
            model_version=candidate.model_version,
            status=ModelStatus.ACTIVE,
            training_start=candidate.training_start,
            training_end=candidate.training_end,
            training_samples=candidate.training_samples,
            validation_samples=candidate.validation_samples,
            feature_schema_version=candidate.feature_schema_version,
            target_definition=candidate.target_definition,
            strategy_version=candidate.strategy_version,
            config_hash=candidate.config_hash,
            metrics=candidate.metrics,
            artifact_path=candidate.artifact_path,
            rejection_reason=None,
            promoted_at=ts,
            retired_at=None,
            created_at=candidate.created_at,
        )

        retired: ModelMetadata | None = None
        if current_active is not None and current_active.model_uuid != candidate.model_uuid:
            retired = ModelMetadata(
                model_uuid=current_active.model_uuid,
                model_version=current_active.model_version,
                status=ModelStatus.RETIRED,
                training_start=current_active.training_start,
                training_end=current_active.training_end,
                training_samples=current_active.training_samples,
                validation_samples=current_active.validation_samples,
                feature_schema_version=current_active.feature_schema_version,
                target_definition=current_active.target_definition,
                strategy_version=current_active.strategy_version,
                config_hash=current_active.config_hash,
                metrics=current_active.metrics,
                artifact_path=current_active.artifact_path,
                rejection_reason=current_active.rejection_reason,
                promoted_at=current_active.promoted_at,
                retired_at=ts,
                created_at=current_active.created_at,
            )

        return promoted, retired

    @staticmethod
    def rollback_to_model(
        target_model: ModelMetadata,
        current_active: ModelMetadata | None,
        reason: str,
        now: datetime | None = None,
    ) -> tuple[ModelMetadata, ModelMetadata | None]:
        """Rollback active state to a previously validated model."""
        ts = now or utc_now()
        # Verify artifact exists
        StatisticalCalibrator.load(target_model.artifact_path)

        restored = ModelMetadata(
            model_uuid=target_model.model_uuid,
            model_version=target_model.model_version,
            status=ModelStatus.ACTIVE,
            training_start=target_model.training_start,
            training_end=target_model.training_end,
            training_samples=target_model.training_samples,
            validation_samples=target_model.validation_samples,
            feature_schema_version=target_model.feature_schema_version,
            target_definition=target_model.target_definition,
            strategy_version=target_model.strategy_version,
            config_hash=target_model.config_hash,
            metrics=target_model.metrics,
            artifact_path=target_model.artifact_path,
            rejection_reason=None,
            promoted_at=ts,
            retired_at=None,
            created_at=target_model.created_at,
        )

        retired: ModelMetadata | None = None
        if current_active is not None and current_active.model_uuid != target_model.model_uuid:
            retired = ModelMetadata(
                model_uuid=current_active.model_uuid,
                model_version=current_active.model_version,
                status=ModelStatus.RETIRED,
                training_start=current_active.training_start,
                training_end=current_active.training_end,
                training_samples=current_active.training_samples,
                validation_samples=current_active.validation_samples,
                feature_schema_version=current_active.feature_schema_version,
                target_definition=current_active.target_definition,
                strategy_version=current_active.strategy_version,
                config_hash=current_active.config_hash,
                metrics=current_active.metrics,
                artifact_path=current_active.artifact_path,
                rejection_reason=f"Rollback to {target_model.model_uuid}: {reason}",
                promoted_at=current_active.promoted_at,
                retired_at=ts,
                created_at=current_active.created_at,
            )

        return restored, retired
