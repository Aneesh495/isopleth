"""Comprehensive spatial, spectral, conservation, and stability evaluation metrics (I20).

Evaluates long-horizon rollouts using rigorous physical metrics, spectral power discrepancies,
Fourier phase errors, mass balance residuals, and stability diagnostics.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

@dataclass
class EvaluationMetrics:
    # Spatial errors
    relative_l2_error: float
    l1_error: float
    linf_error: float
    # Spectral errors
    spectral_l1_mismatch: float
    phase_error_mean: float
    # Physical conservation residuals
    mass_conservation_residual: float
    max_mass_deviation: float
    # Stability diagnostics
    completed_horizon_steps: int
    is_stable: bool
    negative_depth_count: int
    blowup_event: bool

    def to_dict(self) -> Dict[str, float]:
        return {
            "relative_l2_error": self.relative_l2_error,
            "l1_error": self.l1_error,
            "linf_error": self.linf_error,
            "spectral_l1_mismatch": self.spectral_l1_mismatch,
            "phase_error_mean": self.phase_error_mean,
            "mass_conservation_residual": self.mass_conservation_residual,
            "max_mass_deviation": self.max_mass_deviation,
            "completed_horizon_steps": float(self.completed_horizon_steps),
            "is_stable": float(self.is_stable),
            "negative_depth_count": float(self.negative_depth_count),
            "blowup_event": float(self.blowup_event),
        }


def _weighted_product(*values: float) -> float:
    """Combine finite factors without intermediate underflow or overflow."""
    if not all(math.isfinite(value) for value in values):
        return math.prod(values)
    if any(value == 0.0 for value in values):
        return 0.0
    mantissa, exponent = 1.0, 0
    for value in values:
        part, power = math.frexp(value)
        mantissa *= part
        exponent += power
    try:
        return math.ldexp(mantissa, exponent)
    except OverflowError:
        return math.copysign(math.inf, mantissa)


def _weighted_field_sum(field: torch.Tensor, weights: Tuple[float, ...]) -> float:
    total = float(torch.sum(field).item())
    if math.isfinite(total):
        return _weighted_product(total, *weights)
    # A finite field can overflow before its physical cell measures are
    # applied. Rescale only this exceptional reduction.
    scale = float(field.abs().max().item())
    if not math.isfinite(scale) or scale == 0.0:
        return _weighted_product(total, *weights)
    normalized_total = float(torch.sum(field / scale).item())
    return _weighted_product(normalized_total, scale, *weights)


class TrajectoryEvaluator:
    """Evaluates predicted physical trajectories against ground truth references."""

    @staticmethod
    def _require_matching_fields(pred: torch.Tensor, target: torch.Tensor) -> None:
        if pred.shape != target.shape:
            raise ValueError("Prediction and target field shapes must match")
        if pred.numel() == 0:
            raise ValueError("Cannot evaluate an empty field")

    @staticmethod
    def compute_spatial_metrics(pred: torch.Tensor, target: torch.Tensor) -> Tuple[float, float, float]:
        """Compute relative L2, MAE L1, and Linf."""
        TrajectoryEvaluator._require_matching_fields(pred, target)
        if pred.is_floating_point() and target.is_floating_point():
            p, t = pred.to(torch.float64), target.to(torch.float64)
            scale = float(torch.maximum(p.abs().max(), t.abs().max()).item())
            if math.isfinite(scale):
                if scale == 0.0:
                    return 0.0, 0.0, 0.0
                diff = p - t
                # Subtract before scaling where the represented difference is
                # finite; otherwise subtract the normalized operands.
                scaled_diff = torch.where(torch.isfinite(diff), diff / scale,
                                          p / scale - t / scale)
                nd = float(torch.linalg.vector_norm(scaled_diff).item())
                nt = float(torch.linalg.vector_norm(t / scale).item())
                if scale < 1.0:
                    relative = (nd * scale) / (nt * scale + 1e-12)
                else:
                    relative = nd / (nt + 1e-12 / scale)
                return (relative, float(scaled_diff.abs().mean().item()) * scale,
                        float(scaled_diff.abs().max().item()) * scale)
        # Preserve the existing handling of non-real or nonfinite fields.
        diff = pred - target
        norm_diff = torch.norm(diff)
        norm_target = torch.norm(target)
        rel_l2 = float((norm_diff / (norm_target + 1e-12)).item())
        l1 = float(torch.mean(torch.abs(diff)).item())
        linf = float(torch.max(torch.abs(diff)).item())
        return rel_l2, l1, linf

    @staticmethod
    def compute_spectral_metrics(pred: torch.Tensor, target: torch.Tensor) -> Tuple[float, float]:
        """Compute power spectral L1 difference and mean phase angle error."""
        TrajectoryEvaluator._require_matching_fields(pred, target)
        if pred.ndim < 1:
            raise ValueError("Spectral metrics need a spatial dimension")
        # Preserve the established transform axes and ordinary arithmetic.
        # Finite fields can nevertheless overflow their unnormalized Fourier
        # coefficients, magnitudes or mean in the source dtype.
        transform = (lambda value: torch.fft.rfft(value, dim=-1)) if pred.ndim <= 2 else (
            lambda value: torch.fft.rfft2(value, dim=(-2, -1))
        )
        fft_p, fft_t = transform(pred), transform(target)
        spec_l1 = float(torch.mean(torch.abs(torch.abs(fft_p) - torch.abs(fft_t))).item())
        if not math.isfinite(spec_l1):
            if pred.is_floating_point() and target.is_floating_point() and bool(
                torch.isfinite(pred).all().item() and torch.isfinite(target).all().item()
            ):
                p, t = pred.to(torch.float64), target.to(torch.float64)
                scale = max(float(p.abs().max().item()), float(t.abs().max().item()))
                if scale > 0.0:
                    fft_p, fft_t = transform(p / scale), transform(t / scale)
                    normalized = float(torch.mean(torch.abs(torch.abs(fft_p) - torch.abs(fft_t))).item())
                    spec_l1 = normalized * scale

        # Phase angle error: angle(fft_p) - angle(fft_t)
        angle_p = torch.angle(fft_p)
        angle_t = torch.angle(fft_t)
        phase_diff = torch.abs(torch.atan2(torch.sin(angle_p - angle_t), torch.cos(angle_p - angle_t)))
        phase_err = float(torch.mean(phase_diff).item())

        return spec_l1, phase_err

    @staticmethod
    def compute_conservation_metrics(
        pred_trajectory: torch.Tensor,
        init_state: torch.Tensor,
        cell_measures: Tuple[float, ...],
    ) -> Tuple[float, float]:
        """Compute relative mass balance residual and maximum trajectory mass deviation."""
        # Trajectory shape: [T+1, ...]. Keep the established channel-zero
        # convention for multi-channel 2D fields.
        if not cell_measures:
            raise ValueError("Conservation metrics need cell measures")
        weights = (cell_measures[0],) if len(cell_measures) == 1 else tuple(cell_measures[:2])

        def primary(field: torch.Tensor) -> torch.Tensor:
            if len(weights) == 2 and field.ndim >= 3:
                field = field[0]
            if field.is_complex():
                raise ValueError("Conservation metrics require real fields")
            return field.to(torch.float64)

        initial = primary(init_state)
        m0 = _weighted_field_sum(initial, weights)
        deviations = []
        for step in pred_trajectory:
            field = primary(step)
            TrajectoryEvaluator._require_matching_fields(field, initial)
            delta = field - initial
            if bool(torch.isfinite(delta).all().item()):
                # Integrate the change itself: subtracting two rounded
                # totals can hide a small but represented cellwise drift.
                change = _weighted_field_sum(delta, weights)
            elif bool(torch.isfinite(field).all().item()) and bool(torch.isfinite(initial).all().item()):
                scale = max(float(field.abs().max().item()), float(initial.abs().max().item()))
                scaled = torch.where(torch.isfinite(delta), delta / scale,
                                     field / scale - initial / scale)
                change = _weighted_field_sum(scaled, (scale, *weights))
            else:
                # Preserve the nonfinite diagnostic rather than presenting
                # an invalid field as conserved.
                change = _weighted_field_sum(field, weights) - m0
            deviations.append(abs(change))
        max_dev = max(deviations)
        denom = max(1.0, abs(m0))
        rel_residual = max_dev / denom
        return rel_residual, max_dev

    @classmethod
    def evaluate_rollout(
        cls,
        pred_trajectory: torch.Tensor,
        target_trajectory: torch.Tensor,
        cell_measures: Tuple[float, ...],
        is_stable: bool = True,
        completed_steps: int = 50,
    ) -> EvaluationMetrics:
        """Run full evaluation suite over trajectory."""
        if pred_trajectory.ndim < 2 or target_trajectory.ndim < 2:
            raise ValueError("Rollout metrics need time and spatial dimensions")
        if pred_trajectory.shape[1:] != target_trajectory.shape[1:]:
            raise ValueError("Prediction and target field shapes must match")
        T = min(pred_trajectory.shape[0], target_trajectory.shape[0])
        if T == 0:
            raise ValueError("Cannot evaluate an empty trajectory")
        pred_valid = pred_trajectory[:T]
        target_valid = target_trajectory[:T]

        rel_l2, l1, linf = cls.compute_spatial_metrics(pred_valid, target_valid)
        spec_l1, phase_err = cls.compute_spectral_metrics(pred_valid[-1], target_valid[-1])
        rel_cons, max_dev = cls.compute_conservation_metrics(pred_valid, pred_valid[0], cell_measures)

        # Check negative depth in channel 0 if 2D shallow water
        neg_depth = 0
        if pred_valid.ndim >= 4:
            h_slice = pred_valid[:, 0]
            neg_depth = int(torch.sum(h_slice < 0.0).item())

        is_finite = bool(torch.all(torch.isfinite(pred_valid)).item())
        blowup = not (is_stable and is_finite)

        return EvaluationMetrics(
            relative_l2_error=rel_l2,
            l1_error=l1,
            linf_error=linf,
            spectral_l1_mismatch=spec_l1,
            phase_error_mean=phase_err,
            mass_conservation_residual=rel_cons,
            max_mass_deviation=max_dev,
            completed_horizon_steps=completed_steps,
            is_stable=not blowup,
            negative_depth_count=neg_depth,
            blowup_event=blowup,
        )
