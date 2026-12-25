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
