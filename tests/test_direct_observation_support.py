"""Independent coordinate-selection matrix and null vector controls."""
import unittest
import numpy as np
import torch
from isopleth.inverse.observations import SparseObservationOperator


class DirectObservationSupportTests(unittest.TestCase):
    def test_sparse_trajectory_has_exact_observation_nullspace(self):
        trajectory = torch.arange(30, dtype=torch.float32).reshape(5, 6)
        times = torch.arange(5, dtype=torch.float32)
        op = SparseObservationOperator(spatial_fraction=.5, temporal_stride=2, noise_std=0, seed=1835)
        record = op.observe_1d(trajectory, times)
        support = record.direct_sampling_support()
        mask = record.mask.numpy().ravel()
        # Independent explicit coordinate selection matrix; keep this tiny.
        matrix = np.eye(trajectory.numel())[mask]
        self.assertEqual(support.trajectory_rank, np.linalg.matrix_rank(matrix))
        self.assertEqual(support.trajectory_nullity, trajectory.numel() - matrix.shape[0])
        self.assertEqual((support.initial_coordinates, support.initial_rank, support.initial_nullity), (6,3,3))
        changed = trajectory.clone()
        changed[~record.mask] += 1000.
        replay = op.observe_1d(changed, times)
        self.assertTrue(torch.equal(record.observed_values, replay.observed_values))
        self.assertFalse(torch.equal(trajectory, changed))

    def test_multichannel_complete_and_decimated_support(self):
        trajectory = torch.zeros(4, 2, 3, 3)
        times = torch.arange(4, dtype=torch.float32)
        full = SparseObservationOperator(spatial_fraction=1., temporal_stride=1, noise_std=0).observe_2d(trajectory,times)
        self.assertEqual(full.direct_sampling_support().trajectory_nullity,0)
        decimated = SparseObservationOperator(spatial_fraction=1., temporal_stride=2, noise_std=0).observe_2d(trajectory,times)
        support = decimated.direct_sampling_support()
        self.assertEqual(support.initial_rank,18)
        self.assertEqual(support.trajectory_rank,36)
        self.assertEqual(support.trajectory_nullity,36)
        decimated.mask = decimated.mask.float()
        with self.assertRaisesRegex(ValueError, "Boolean"):
            decimated.direct_sampling_support()

    def test_public_generator_reexports_still_resolve_after_direct_observation_import(self):
        from isopleth.data import TrajectoryGenerator
        from isopleth.data.generators import TrajectoryGenerator as Direct
        from isopleth.numerics.burgers import Burgers1DSolver
        self.assertIs(TrajectoryGenerator, Direct)
        self.assertTrue(callable(Burgers1DSolver))

    def test_seeded_noise_is_replayable_and_does_not_consume_global_rng(self):
        times = torch.arange(4, dtype=torch.float64)
        trajectory = torch.arange(24, dtype=torch.float64).reshape(4, 6)
        op = SparseObservationOperator(spatial_fraction=.5, temporal_stride=2, noise_std=.15, seed=91)
        global_state = torch.random.get_rng_state().clone()
        first = op.observe_1d(trajectory, times)
        self.assertTrue(torch.equal(global_state, torch.random.get_rng_state()))
        # Changing only unobserved values cannot change noisy measurements.
        changed = trajectory.clone()
        changed[~first.mask] += 10000.
        second = op.observe_1d(changed, times)
        self.assertTrue(torch.equal(first.sensor_indices, second.sensor_indices))
        self.assertTrue(torch.equal(first.observed_values, second.observed_values))
        generator = torch.Generator(device="cpu").manual_seed(91)
        selected = trajectory[::2][:, first.sensor_indices]
        noise = torch.randn(selected.shape, generator=generator, dtype=selected.dtype) * .15
        self.assertTrue(torch.equal(first.observed_values, selected + noise))

    def test_noncontiguous_multichannel_observation_matches_scalar_index_oracle(self):
        trajectory = torch.arange(60, dtype=torch.float64).reshape(5, 2, 2, 3).transpose(-1, -2)
        self.assertFalse(trajectory.is_contiguous())
        times = torch.arange(5, dtype=torch.float64)
        op = SparseObservationOperator(spatial_fraction=.5, temporal_stride=2, noise_std=0, seed=7)
        rec = op.observe_2d(trajectory, times)
        expected = torch.stack([torch.stack([torch.stack([
            trajectory[t, c, int(index) // trajectory.shape[-1], int(index) % trajectory.shape[-1]]
            for index in rec.sensor_indices]) for c in range(2)]) for t in (0, 2, 4)])
        self.assertTrue(torch.equal(rec.observed_values, expected))
        self.assertEqual(int(rec.mask.sum()), 3 * 2 * len(rec.sensor_indices))
        self.assertTrue(torch.equal(rec.times_observed, times[::2]))

    def test_small_grids_cap_minimum_sensor_count_at_available_cells(self):
        op = SparseObservationOperator(spatial_fraction=.1, temporal_stride=1, noise_std=0)
        rec = op.observe_1d(torch.ones(2, 1), torch.arange(2))
        self.assertEqual(tuple(rec.observed_values.shape), (2, 1))
        rec2 = op.observe_2d(torch.ones(2, 3, 1, 2), torch.arange(2))
        self.assertEqual(tuple(rec2.observed_values.shape), (2, 3, 2))
        self.assertTrue(bool(rec2.mask.all()))
