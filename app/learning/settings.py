"""Validated configuration for Phase 4 adaptive learning (Section 30).

All settings have safe, conservative defaults:
- No network/cloud dependencies.
- Local model artifact paths under data/models.
- Validated numeric ranges and boolean parsing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from app.errors import ConfigError

LEARNING_ENV_KEYS: tuple[str, ...] = (
    "LEARNING_ENABLED",
    "LEARNING_MIN_SAMPLES",
    "LEARNING_LOOKBACK_DAYS",
    "LEARNING_EVALUATION_HORIZON",
    "LEARNING_MIN_TRAIN_SAMPLES",
    "LEARNING_MIN_VALIDATION_SAMPLES",
    "LEARNING_MODEL_VERSION",
    "LEARNING_DRIFT_WINDOW",
    "LEARNING_OUT_OF_DISTRIBUTION_ENABLED",
    "LEARNING_MODELS_DIR",
)


def _parse_bool(key: str, raw: Any, default: bool = True) -> bool:
    if raw is None:
        return default
    text = str(raw).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{key} must be a boolean (true/false), got {raw!r}")


def _parse_int(key: str, raw: Any, default: int, min_val: int = 1) -> int:
    if raw is None:
        return default
    try:
        val = int(str(raw).strip())
        if val < min_val:
            raise ConfigError(f"{key} must be at least {min_val}, got {val}")
        return val
    except (TypeError, ValueError):
        raise ConfigError(f"{key} must be an integer, got {raw!r}") from None


@dataclass(frozen=True, slots=True)
class LearningSettings:
    """Settings controlling Phase 4 adaptive learning."""

    enabled: bool = True
    min_samples: int = 20
    lookback_days: int = 90
    evaluation_horizon: int = 24
    min_train_samples: int = 20
    min_validation_samples: int = 10
    model_version: str = "1.0.0"
    drift_window: int = 20
    ood_enabled: bool = True
    ood_max_z: float = 4.0
    models_dir: Path = Path("data/models")

    @classmethod
    def from_mapping(
        cls, values: Mapping[str, Any], *, base_dir: Path | None = None
    ) -> LearningSettings:
        """Create LearningSettings from environment or config mapping."""
        root = base_dir or Path.cwd()
        raw_dir = values.get("LEARNING_MODELS_DIR")
        models_dir = Path(raw_dir) if raw_dir else Path("data/models")
        if not models_dir.is_absolute():
            models_dir = root / models_dir

        return cls(
            enabled=_parse_bool("LEARNING_ENABLED", values.get("LEARNING_ENABLED"), default=True),
            min_samples=_parse_int("LEARNING_MIN_SAMPLES", values.get("LEARNING_MIN_SAMPLES"), default=20, min_val=5),
            lookback_days=_parse_int("LEARNING_LOOKBACK_DAYS", values.get("LEARNING_LOOKBACK_DAYS"), default=90, min_val=1),
            evaluation_horizon=_parse_int("LEARNING_EVALUATION_HORIZON", values.get("LEARNING_EVALUATION_HORIZON"), default=24, min_val=1),
            min_train_samples=_parse_int("LEARNING_MIN_TRAIN_SAMPLES", values.get("LEARNING_MIN_TRAIN_SAMPLES"), default=20, min_val=5),
            min_validation_samples=_parse_int("LEARNING_MIN_VALIDATION_SAMPLES", values.get("LEARNING_MIN_VALIDATION_SAMPLES"), default=10, min_val=2),
            model_version=str(values.get("LEARNING_MODEL_VERSION") or "1.0.0").strip(),
            drift_window=_parse_int("LEARNING_DRIFT_WINDOW", values.get("LEARNING_DRIFT_WINDOW"), default=20, min_val=5),
            ood_enabled=_parse_bool("LEARNING_OUT_OF_DISTRIBUTION_ENABLED", values.get("LEARNING_OUT_OF_DISTRIBUTION_ENABLED"), default=True),
            ood_max_z=4.0,
            models_dir=models_dir,
        )
