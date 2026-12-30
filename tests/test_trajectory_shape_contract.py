"""Trajectory metric contracts prevent accidental spatial broadcasting."""
import unittest
import torch

from isopleth.evaluation.metrics import TrajectoryEvaluator


class TrajectoryShapeContract(unittest.TestCase):
    def test_direct_metrics_reject_spatial_broadcasting(self):
        a = torch.ones(2, 1)
        b = torch.ones(2, 3)
        with self.assertRaises(ValueError):
            TrajectoryEvaluator.compute_spatial_metrics(a, b)
        with self.assertRaises(ValueError):
            TrajectoryEvaluator.compute_spectral_metrics(a, b)

    def test_rollout_keeps_time_truncation_but_rejects_mismatched_fields(self):
        a = torch.ones(3, 2, 1)
        b = torch.ones(4, 2, 3)
        with self.assertRaises(ValueError):
            TrajectoryEvaluator.evaluate_rollout(a, b, (1.0,))
        valid = TrajectoryEvaluator.evaluate_rollout(
            torch.ones(3, 2), torch.ones(4, 2), (1.0,))
        self.assertEqual(valid.relative_l2_error, 0.0)

    def test_empty_field_is_not_a_measurement(self):
        with self.assertRaises(ValueError):
            TrajectoryEvaluator.compute_spatial_metrics(torch.empty(0), torch.empty(0))
        with self.assertRaises(ValueError):
            TrajectoryEvaluator.compute_spectral_metrics(torch.empty(0), torch.empty(0))
        with self.assertRaises(ValueError):
            TrajectoryEvaluator.evaluate_rollout(torch.empty(0, 2), torch.empty(0, 2), (1.0,))

    def test_relative_norm_and_mean_are_scale_safe_for_synthetic_fields(self):
        for dtype, scale in ((torch.float32, 1e30), (torch.float32, 1e-20),
                             (torch.float64, 1e200), (torch.float64, 1e-200)):
            a = torch.tensor([3.0, 4.0], dtype=dtype) * scale
            b = torch.zeros_like(a)
            rel, mean, maximum = TrajectoryEvaluator.compute_spatial_metrics(b, a)
            represented_scale = float(a[0].item()) / 3.0
            expected = (5.0 * represented_scale) / (5.0 * represented_scale + 1e-12)
            self.assertAlmostEqual(rel / expected, 1.0, places=6)
            self.assertAlmostEqual(mean / (3.5 * represented_scale), 1.0, places=6)
            self.assertAlmostEqual(maximum / (4 * represented_scale), 1.0, places=6)
        a = torch.tensor([1.6e308, 1.6e308], dtype=torch.float64)
        b = torch.zeros_like(a)
        rel, mean, maximum = TrajectoryEvaluator.compute_spatial_metrics(b, a)
        self.assertEqual(rel, 1.0)
        self.assertAlmostEqual(mean / 1.6e308, 1.0, places=12)
        self.assertEqual(maximum, 1.6e308)

    def test_conservation_retains_small_representable_drift(self):
        init = torch.tensor([1e16, 1.0], dtype=torch.float64)
        trajectory = torch.tensor([[1e16, 2.0], [1e16, 0.0]], dtype=torch.float64)
        relative, maximum = TrajectoryEvaluator.compute_conservation_metrics(
            trajectory, init, (1.0,))
        self.assertEqual(maximum, 1.0)
        self.assertAlmostEqual(relative / 1e-16, 1.0, places=12)

    def test_conservation_is_scale_safe_for_synthetic_cell_measures(self):
        init = torch.tensor([1.6e308, 1.6e308], dtype=torch.float64)
        trajectory = torch.tensor([[1.2e308, 1.6e308]], dtype=torch.float64)
        relative, maximum = TrajectoryEvaluator.compute_conservation_metrics(
            trajectory, init, (1e-308,))
        self.assertAlmostEqual(maximum / 0.4, 1.0, places=12)
        self.assertAlmostEqual(relative / 0.125, 1.0, places=12)

        init = torch.tensor([-1.6e308], dtype=torch.float64)
        trajectory = torch.tensor([[1.6e308]], dtype=torch.float64)
        relative, maximum = TrajectoryEvaluator.compute_conservation_metrics(
            trajectory, init, (1e-308,))
        self.assertAlmostEqual(maximum / 3.2, 1.0, places=12)
        self.assertAlmostEqual(relative, 2.0, places=12)

        init = torch.tensor([[[1e308, 1e308]], [[3.0, 4.0]]], dtype=torch.float64)
        trajectory = init.unsqueeze(0).clone()
        trajectory[0, 0, 0, 0] = 0.0
        trajectory[0, 1] = 1e308  # unrelated channel must not affect volume
        relative, maximum = TrajectoryEvaluator.compute_conservation_metrics(
            trajectory, init, (1e-200, 1e-150))
        self.assertAlmostEqual(maximum / 1e-42, 1.0, places=12)
        self.assertAlmostEqual(relative / 1e-42, 1.0, places=12)
