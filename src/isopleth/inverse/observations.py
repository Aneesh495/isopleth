"""Sparse observation operators and noise contracts (I21).

Applies spatial point-sensor subsampling, temporal decimation, and calibrated Gaussian noise.
Prevents unobserved state leakage into inverse problems via strict boolean masks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import torch

@dataclass(frozen=True)
class DirectObservationSupport:
    """Exact coordinate-sampling rank, before any dynamical model or prior.

    Each selected scalar coordinate is a row of an identity matrix. This
    says nothing about dynamical observability or inferred latent variables.
    """
    initial_coordinates: int
    initial_rank: int
    initial_nullity: int
    trajectory_coordinates: int
    trajectory_rank: int
    trajectory_nullity: int


@dataclass
class ObservationRecord:
    observed_values: torch.Tensor    # [T_obs, n_sensors, ...]
    mask: torch.Tensor               # Boolean mask [T_total, ...]
    sensor_indices: torch.Tensor     # Sensor coordinate or linear indices
    times_observed: torch.Tensor     # Actual observation timestamps
    noise_sigma: float
    temporal_subsample_stride: int
    spatial_coverage_fraction: float

    def direct_sampling_support(self) -> DirectObservationSupport:
        """Certify the known direct sampling nullspace from the actual mask."""
        mask = self.mask
        if mask.dtype != torch.bool or mask.ndim not in (2, 4) or mask.numel() == 0:
            raise ValueError("direct observation support requires a nonempty Boolean 1D/2D trajectory mask")
        initial = mask[0]
        initial_rank = int(torch.count_nonzero(initial).item())
        rank = int(torch.count_nonzero(mask).item())
        return DirectObservationSupport(
            initial.numel(), initial_rank, initial.numel() - initial_rank,
            mask.numel(), rank, mask.numel() - rank,
        )

class SparseObservationOperator:
    """Simulates sparse point sensors and noisy temporal measurements."""

    def __init__(
        self,
        spatial_fraction: float = 0.10,
        temporal_stride: int = 5,
        noise_std: float = 0.05,
        seed: int = 42,
    ) -> None:
        if not math.isfinite(spatial_fraction) or not 0 < spatial_fraction <= 1:
            raise ValueError("spatial fraction must be finite and in (0, 1]")
        if isinstance(temporal_stride, bool) or not isinstance(temporal_stride, (int, np.integer)) or temporal_stride <= 0:
            raise ValueError("temporal stride must be a positive integer")
        if not math.isfinite(noise_std) or noise_std < 0:
            raise ValueError("noise standard deviation must be finite and nonnegative")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**64:
            raise ValueError("seed must fit an unsigned 64-bit integer")
        self.spatial_fraction = spatial_fraction
        self.temporal_stride = temporal_stride
        self.noise_std = noise_std
        self.seed = int(seed)

    @staticmethod
    def _validate(trajectory: torch.Tensor, times: torch.Tensor, ndim: int) -> None:
        if trajectory.ndim != ndim or any(size == 0 for size in trajectory.shape):
            raise ValueError("trajectory must have the documented nonempty shape")
        if not trajectory.is_floating_point():
            raise ValueError("trajectory must contain real floating point fields")
        if times.ndim != 1 or times.numel() != trajectory.shape[0]:
            raise ValueError("timestamps must match the trajectory length")

    def _with_noise(self, values: torch.Tensor) -> torch.Tensor:
        if self.noise_std == 0:
            return values
        # A private seeded stream makes replay independent of training RNG
        # consumption. Device/dtype algorithms are not cross-platform promises.
        generator = torch.Generator(device=values.device).manual_seed(self.seed)
        noise = torch.randn(values.shape, dtype=values.dtype, device=values.device,
                            generator=generator)
        return values + noise * self.noise_std

    def observe_1d(
        self,
        trajectory: torch.Tensor,
        times: torch.Tensor,
    ) -> ObservationRecord:
        """Observe 1D trajectory [T+1, nx]."""
        self._validate(trajectory, times, 2)
        T_total, nx = trajectory.shape[-2], trajectory.shape[-1]
        rng = np.random.default_rng(self.seed)

        # Select sparse sensor locations
        n_sensors = min(nx, max(2, int(round(nx * self.spatial_fraction))))
        sensor_idx = np.sort(rng.choice(nx, size=n_sensors, replace=False))
        sensor_tensor = torch.tensor(sensor_idx, dtype=torch.long, device=trajectory.device)

        # Subsample time
        time_indices = np.arange(0, T_total, self.temporal_stride)
        time_tensor = torch.tensor(time_indices, dtype=torch.long, device=trajectory.device)

        # Spatial-temporal mask
        mask = torch.zeros_like(trajectory, dtype=torch.bool)
        mask[time_tensor[:, None], sensor_tensor[None, :]] = True

        # Extract values and add Gaussian noise
        raw_obs = trajectory[time_tensor[:, None], sensor_tensor[None, :]]
        observed_noisy = self._with_noise(raw_obs)

        return ObservationRecord(
            observed_values=observed_noisy,
            mask=mask,
            sensor_indices=sensor_tensor,
            times_observed=times[time_tensor.to(times.device)],
            noise_sigma=self.noise_std,
            temporal_subsample_stride=self.temporal_stride,
            spatial_coverage_fraction=self.spatial_fraction,
        )

    def observe_2d(
        self,
        trajectory: torch.Tensor,
        times: torch.Tensor,
    ) -> ObservationRecord:
        """Observe 2D trajectory [T+1, C, ny, nx]."""
        self._validate(trajectory, times, 4)
        T_total = trajectory.shape[0]
        C, ny, nx = trajectory.shape[1], trajectory.shape[2], trajectory.shape[3]
        total_cells = ny * nx
        rng = np.random.default_rng(self.seed)

        n_sensors = min(total_cells, max(4, int(round(total_cells * self.spatial_fraction))))
        linear_sensor_idx = np.sort(rng.choice(total_cells, size=n_sensors, replace=False))
        sensor_tensor = torch.tensor(linear_sensor_idx, dtype=torch.long, device=trajectory.device)

        time_indices = np.arange(0, T_total, self.temporal_stride)
        time_tensor = torch.tensor(time_indices, dtype=torch.long, device=trajectory.device)

        rows = sensor_tensor // nx
        cols = sensor_tensor % nx
        mask = torch.zeros_like(trajectory, dtype=torch.bool)
        mask[time_tensor[:, None], :, rows[None, :], cols[None, :]] = True

        # Extract observations
        # Advanced indexing yields [T_obs, n_sensors, C]. Transpose into
        # the public layout without flattening/copying a strided full field.
        raw_obs = trajectory[time_tensor[:, None], :, rows[None, :], cols[None, :]].transpose(1, 2).contiguous()
        observed_noisy = self._with_noise(raw_obs)

        return ObservationRecord(
            observed_values=observed_noisy,
            mask=mask,
            sensor_indices=sensor_tensor,
            times_observed=times[time_tensor.to(times.device)],
            noise_sigma=self.noise_std,
            temporal_subsample_stride=self.temporal_stride,
            spatial_coverage_fraction=self.spatial_fraction,
        )
