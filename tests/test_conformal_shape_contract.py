import unittest
import torch

from isopleth.uncertainty.calibration import ConformalTrajectoryCalibrator
from isopleth.uncertainty.ensembles import EnsemblePrediction


def pred(mean=None, variance=None):
    mean = torch.zeros(2,3) if mean is None else mean
    variance = torch.ones_like(mean) if variance is None else variance
    return EnsemblePrediction(mean,variance,[mean],torch.arange(2),True)


class ConformalShapeContract(unittest.TestCase):
    def test_calibration_rejects_broadcast_truth_and_invalid_variance(self):
        model = ConformalTrajectoryCalibrator()
        normal = pred()
        truth = torch.ones(2,3)
        q = model.fit_calibration_scores([normal]*10,[truth]*10)
        for pair in [(normal,torch.ones(2,1)), (pred(variance=torch.ones(1,3)),truth),
                     (pred(variance=-torch.ones(2,3)),truth),
                     (normal,torch.full((2,3),float("nan")))]:
            with self.assertRaises(ValueError):
                model.fit_calibration_scores([pair[0]]*10,[pair[1]]*10)
            self.assertEqual(model.conformal_quantile,q)
        with self.assertRaises(ValueError):
            model.evaluate_test_coverage([normal],[torch.ones(2,1)])
        with self.assertRaises(ValueError):
            model.predict_intervals(pred(variance=-torch.ones(2,3)))

    def test_calibration_refuses_unsupported_finite_quantile(self):
        with self.assertRaises(ValueError):
            ConformalTrajectoryCalibrator(target_coverage=0.9).fit_calibration_scores(
                [pred()]*2,[torch.ones(2,3)]*2)
        for coverage in (0,1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                ConformalTrajectoryCalibrator(target_coverage=coverage)
        for eps in (0,-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                ConformalTrajectoryCalibrator(eps=eps)
        self.assertGreater(ConformalTrajectoryCalibrator(target_coverage=0.9).fit_calibration_scores(
                [pred()]*9,[torch.ones(2,3)]*9),0)
