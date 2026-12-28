"""Conformal trajectory calibration and coverage evaluation (I19).

Computes distribution-free conformal uncertainty intervals over long-horizon rollouts
using held-out calibration partitions and trajectory-level non-conformity scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from isopleth.uncertainty.ensembles import EnsemblePrediction, TrajectoryEnsemble

@dataclass
class CalibrationReport:
    target_coverage: float
    observed_coverage: float
    conformal_quantile_q: float
    average_band_width: float
    n_calibration_samples: int
    n_test_samples: int
    is_valid_exchangeable: bool

class ConformalTrajectoryCalibrator:
    """Computes conformal uncertainty intervals on held-out calibration trajectories."""

    def __init__(self, target_coverage: float = 0.90, eps: float = 1e-4) -> None:
        if not math.isfinite(target_coverage) or not 0 < target_coverage < 1:
            raise ValueError("Target coverage must be strictly between zero and one")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Calibration epsilon must be finite and positive")
        self.target_coverage = target_coverage
        self.eps = eps
        self.conformal_quantile: Optional[float] = None
        self._n_calibration_samples = 0

    def _validated_std(self, pred, truth=None):
        mean, variance = pred.mean_trajectory, pred.variance_trajectory
        if (mean.shape != variance.shape or mean.numel() == 0 or
                not bool(torch.isfinite(mean).all().item()) or
                not bool((torch.isfinite(variance) & (variance >= 0)).all().item())):
            raise ValueError("Calibration requires matching finite trajectories and nonnegative variances")
        if truth is not None and (truth.shape != mean.shape or not bool(torch.isfinite(truth).all().item())):
            raise ValueError("Calibration truth must match the finite trajectory shape")
        return torch.sqrt(torch.clamp(variance, min=1e-8)) + self.eps

    def fit_calibration_scores(
        self,
        ensemble_predictions: List[EnsemblePrediction],
        ground_truth_trajectories: List[torch.Tensor],
    ) -> float:
        """Compute non-conformity scores and conformal quantile over calibration partition.
        
        Score: s_i = max_{t, x} |y_true - y_mean| / (sqrt(var) + eps)
        """
        if len(ensemble_predictions) != len(ground_truth_trajectories):
            raise ValueError("Mismatched predictions and ground truth count")

        if not ensemble_predictions:
            raise ValueError("At least one calibration pair is required")

        index = math.ceil((len(ensemble_predictions) + 1) * self.target_coverage) - 1
        if index >= len(ensemble_predictions):
            raise ValueError("Calibration sample cannot support the requested finite conformal quantile")
        scores: List[float] = []
        for pred, truth in zip(ensemble_predictions, ground_truth_trajectories):
            mean = pred.mean_trajectory
            std = self._validated_std(pred, truth)

            # Standardized residual: [T+1, ...]
            residual = torch.abs(truth - mean) / std
            s_i = float(torch.max(residual).item())
            if not math.isfinite(s_i):
                raise ValueError("Calibration score is not finite")
            scores.append(s_i)

        scores_arr = np.sort(np.array(scores))
        N = len(scores_arr)
        # The finite order statistic was validated before any update.
        self.conformal_quantile = float(scores_arr[index])
        self._n_calibration_samples = N
        return self.conformal_quantile

    def predict_intervals(
        self,
        pred: EnsemblePrediction,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate calibrated lower and upper trajectory prediction intervals."""
        if self.conformal_quantile is None:
            raise RuntimeError("Calibrator has not been fitted on calibration partition yet")

        mean = pred.mean_trajectory
        std = self._validated_std(pred)
        half_width = self.conformal_quantile * std

        lower = mean - half_width
        upper = mean + half_width
        return lower, upper

    def evaluate_test_coverage(
        self,
        test_predictions: List[EnsemblePrediction],
        test_ground_truth: List[torch.Tensor],
    ) -> CalibrationReport:
        """Evaluate empirical coverage and average interval width on test partition."""
        if self.conformal_quantile is None:
            raise RuntimeError("Calibrator has not been fitted")

        n_eval = len(test_predictions)
        if n_eval != len(test_ground_truth):
            raise ValueError("Mismatched test predictions and ground truth count")
        if n_eval == 0:
            raise ValueError("At least one test pair is required")

        covered_count = 0
        total_width = 0.0

        for pred, truth in zip(test_predictions, test_ground_truth, strict=True):
            self._validated_std(pred, truth)
            lower, upper = self.predict_intervals(pred)
            # Trajectory is covered if lower <= truth <= upper everywhere
            is_covered = bool(torch.all((truth >= lower - 1e-6) & (truth <= upper + 1e-6)).item())
            if is_covered:
                covered_count += 1
            width = float(torch.mean(upper - lower).item())
            total_width += width

        emp_cov = covered_count / n_eval
        avg_w = total_width / n_eval

        return CalibrationReport(
            target_coverage=self.target_coverage,
            observed_coverage=emp_cov,
            conformal_quantile_q=self.conformal_quantile,
            average_band_width=avg_w,
            n_calibration_samples=self._n_calibration_samples,
            n_test_samples=n_eval,
            is_valid_exchangeable=True,
        )


ConformalCalibrator = ConformalTrajectoryCalibrator
