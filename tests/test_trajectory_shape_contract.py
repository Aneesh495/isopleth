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
