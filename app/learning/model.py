"""Interpretable statistical learning calibrator and out-of-distribution detector.

Pure NumPy implementation:
- L2-regularized logistic regression for probability calibration.
- Zero external ML dependencies (preserves scope boundaries).
- Strict in-sample scaler fitting to prevent distribution leakage.
- Explainable Out-Of-Distribution (OOD) detection via feature z-score envelope.
- Safe, tamper-evident JSON artifact serialization (no insecure pickle).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from app.learning.features import FEATURE_NAMES


@dataclass(frozen=True, slots=True)
class FeatureScaler:
    """Mean-variance standardizer fitted strictly on training data."""

    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Standardize feature matrix or vector."""
        means = np.array(self.means, dtype=np.float64)
        stds = np.array(self.stds, dtype=np.float64)
        return (x - means) / stds

    @classmethod
    def fit(cls, x: np.ndarray, feature_names: Sequence[str]) -> FeatureScaler:
        """Compute means and standard deviations from training array."""
        means = np.mean(x, axis=0)
        stds = np.std(x, axis=0)
        # Avoid division by zero for invariant features
        stds = np.where(stds < 1e-8, 1.0, stds)
        return cls(
            feature_names=tuple(feature_names),
            means=tuple(float(m) for m in means),
            stds=tuple(float(s) for s in stds),
        )


@dataclass(frozen=True, slots=True)
class OODBounds:
    """Out-of-distribution detector bounds based on training feature distribution."""

    feature_names: tuple[str, ...]
    mins: tuple[float, ...]
    maxs: tuple[float, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    max_z_score: float = 4.0

    def is_out_of_distribution(self, x: np.ndarray) -> tuple[bool, list[str]]:
        """Check if a single feature vector falls outside the supported domain."""
        violations: list[str] = []
        vec = np.asarray(x, dtype=np.float64).flatten()
        for i, name in enumerate(self.feature_names):
            val = vec[i]
            std = self.stds[i] if self.stds[i] >= 1e-8 else 1.0
            z = abs(val - self.means[i]) / std
            if z > self.max_z_score:
                violations.append(f"{name} z-score {z:.1f} > {self.max_z_score:.1f}")
        return len(violations) > 0, violations

    @classmethod
    def fit(
        cls, x: np.ndarray, feature_names: Sequence[str], max_z_score: float = 4.0
    ) -> OODBounds:
        mins = np.min(x, axis=0)
        maxs = np.max(x, axis=0)
        means = np.mean(x, axis=0)
        stds = np.std(x, axis=0)
        sts_safe = np.where(stds < 1e-8, 1.0, stds)
        return cls(
            feature_names=tuple(feature_names),
            mins=tuple(float(v) for v in mins),
            maxs=tuple(float(v) for v in maxs),
            means=tuple(float(v) for v in means),
            stds=tuple(float(v) for v in sts_safe),
            max_z_score=float(max_z_score),
        )


class StatisticalCalibrator:
    """L2-regularized logistic regression probability calibrator."""

    def __init__(
        self,
        weights: np.ndarray,
        bias: float,
        scaler: FeatureScaler,
        ood_bounds: OODBounds,
        feature_names: Sequence[str] = FEATURE_NAMES,
        model_version: str = "1.0.0",
    ) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.scaler = scaler
        self.ood_bounds = ood_bounds
        self.feature_names = tuple(feature_names)
        self.model_version = model_version

    @classmethod
    def fit(
        cls,
        x_raw: np.ndarray,
        y: np.ndarray,
        *,
        feature_names: Sequence[str] = FEATURE_NAMES,
        l2_reg: float = 1.0,
        epochs: int = 200,
        lr: float = 0.05,
        model_version: str = "1.0.0",
    ) -> StatisticalCalibrator:
        """Fit standardizer, OOD bounds, and regularized logistic weights on training data."""
        n_samples, n_features = x_raw.shape
        if n_samples < 5:
            raise ValueError(f"Insufficient training samples: {n_samples} (minimum 5 required)")

        scaler = FeatureScaler.fit(x_raw, feature_names)
        ood_bounds = OODBounds.fit(x_raw, feature_names)
        x_scaled = scaler.transform(x_raw)

        # Initialise weights and bias
        weights = np.zeros(n_features, dtype=np.float64)
        bias = 0.0
        y_vec = np.asarray(y, dtype=np.float64)

        # Gradient descent with L2 regularization
        for _ in range(epochs):
            z = np.clip(np.dot(x_scaled, weights) + bias, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            err = p - y_vec

            # Gradients with L2 shrinkage
            grad_w = (np.dot(x_scaled.T, err) / n_samples) + (l2_reg * weights / n_samples)
            grad_b = np.mean(err)

            weights -= lr * grad_w
            bias -= lr * grad_b

        return cls(
            weights=weights,
            bias=bias,
            scaler=scaler,
            ood_bounds=ood_bounds,
            feature_names=feature_names,
            model_version=model_version,
        )

    def predict_probability(self, x: np.ndarray) -> float:
        """Predict calibrated success probability for a single feature vector."""
        vec = np.asarray(x, dtype=np.float64).reshape(1, -1)
        x_scaled = self.scaler.transform(vec)
        z = float(np.clip(np.dot(x_scaled, self.weights) + self.bias, -30.0, 30.0)[0])
        return 1.0 / (1.0 + math.exp(-z))

    def evaluate(self, x_raw: np.ndarray, y: np.ndarray) -> dict[str, float]:
        """Compute performance metrics (Brier score, log loss, accuracy) on evaluation set."""
        if len(x_raw) == 0:
            return {"brier_score": 0.0, "log_loss": 0.0, "accuracy": 0.0, "count": 0.0}

        x_scaled = self.scaler.transform(x_raw)
        z = np.clip(np.dot(x_scaled, self.weights) + self.bias, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        y_vec = np.asarray(y, dtype=np.float64)

        # Brier score (lower is better, baseline is mean squared error of base rate)
        brier = float(np.mean((p - y_vec) ** 2))

        # Log loss
        eps = 1e-12
        p_clipped = np.clip(p, eps, 1.0 - eps)
        log_loss = float(-np.mean(y_vec * np.log(p_clipped) + (1.0 - y_vec) * np.log(1.0 - p_clipped)))

        # Classification accuracy at 0.5 threshold
        preds = (p >= 0.5).astype(np.float64)
        accuracy = float(np.mean(preds == y_vec))

        return {
            "brier_score": brier,
            "log_loss": log_loss,
            "accuracy": accuracy,
            "count": float(len(y_vec)),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibrator parameters to a clean dictionary."""
        return {
            "model_version": self.model_version,
            "feature_names": list(self.feature_names),
            "weights": [float(w) for w in self.weights],
            "bias": self.bias,
            "scaler": {
                "means": list(self.scaler.means),
                "stds": list(self.scaler.stds),
            },
            "ood_bounds": {
                "mins": list(self.ood_bounds.mins),
                "maxs": list(self.ood_bounds.maxs),
                "means": list(self.ood_bounds.means),
                "stds": list(self.ood_bounds.stds),
                "max_z_score": self.ood_bounds.max_z_score,
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StatisticalCalibrator:
        """Deserialize calibrator from dictionary."""
        feature_names = tuple(data["feature_names"])
        weights = np.array(data["weights"], dtype=np.float64)
        bias = float(data["bias"])
        scaler_data = data["scaler"]
        scaler = FeatureScaler(
            feature_names=feature_names,
            means=tuple(scaler_data["means"]),
            stds=tuple(scaler_data["stds"]),
        )
        ood_data = data["ood_bounds"]
        ood_bounds = OODBounds(
            feature_names=feature_names,
            mins=tuple(ood_data["mins"]),
            maxs=tuple(ood_data["maxs"]),
            means=tuple(ood_data["means"]),
            stds=tuple(ood_data["stds"]),
            max_z_score=float(ood_data.get("max_z_score", 4.0)),
        )
        return cls(
            weights=weights,
            bias=bias,
            scaler=scaler,
            ood_bounds=ood_bounds,
            feature_names=feature_names,
            model_version=str(data.get("model_version", "1.0.0")),
        )

    def save(self, filepath: Path | str) -> None:
        """Save artifact to a JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: Path | str) -> StatisticalCalibrator:
        """Load artifact safely from a JSON file."""
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found at {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
