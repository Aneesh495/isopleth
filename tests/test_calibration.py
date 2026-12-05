"""Tests for ensemble uncertainty and conformal trajectory calibration (I19)."""

import pytest
import torch

from isopleth.models.flux_operator import MultiscaleFaceFluxOperator1D
from isopleth.uncertainty.calibration import ConformalTrajectoryCalibrator
from isopleth.uncertainty.ensembles import TrajectoryEnsemble

def test_ensemble_prediction_and_variance():
    m1 = MultiscaleFaceFluxOperator1D(in_channels=1, out_channels=1, hidden_channels=16, modes=4, num_layers=1)
    m2 = MultiscaleFaceFluxOperator1D(in_channels=1, out_channels=1, hidden_channels=16, modes=4, num_layers=1)
    ensemble = TrajectoryEnsemble([m1, m2])

    x_init = torch.sin(2.0 * 3.14159 * torch.linspace(0, 1, 32))
    pred = ensemble.predict_1d(x_init, dx=1.0 / 32, dt=0.01, steps=5)

    assert pred.mean_trajectory.shape == (6, 32)
    assert pred.variance_trajectory.shape == (6, 32)
    assert torch.all(pred.variance_trajectory >= 0.0)

def test_conformal_calibrator_fitting_and_intervals():
    calibrator = ConformalTrajectoryCalibrator(target_coverage=0.90)

    # Synthetic calibration predictions and ground truth
    preds = []
    truths = []
    for _ in range(10):
        mean = torch.randn(6, 32)
        var = torch.abs(torch.randn(6, 32)) * 0.1 + 0.01
        truth = mean + torch.randn(6, 32) * 0.1
        from isopleth.uncertainty.ensembles import EnsemblePrediction
        preds.append(EnsemblePrediction(mean, var, [mean, mean], torch.linspace(0, 0.05, 6), True))
        truths.append(truth)

    q = calibrator.fit_calibration_scores(preds, truths)
    assert q > 0.0

    lower, upper = calibrator.predict_intervals(preds[0])
    assert torch.all(upper >= lower)

    report = calibrator.evaluate_test_coverage(preds, truths)
    assert report.observed_coverage >= 0.0
    assert report.observed_coverage <= 1.0
    assert report.average_band_width > 0.0


@pytest.fixture
def prediction_and_truth():
    from isopleth.uncertainty.ensembles import EnsemblePrediction

    mean = torch.zeros(2, 3)
    pred = EnsemblePrediction(mean, torch.ones_like(mean), [mean, mean], torch.arange(2), True)
    return pred, torch.ones_like(mean)


def test_report_distinguishes_calibration_and_test_counts(prediction_and_truth):
    pred, truth = prediction_and_truth
    calibrator = ConformalTrajectoryCalibrator()
    calibrator.fit_calibration_scores([pred] * 10, [truth] * 10)

    report = calibrator.evaluate_test_coverage([pred] * 3, [truth] * 3)

    assert report.n_calibration_samples == 10
    assert report.n_test_samples == 3
    assert report.observed_coverage == 1.0


@pytest.mark.parametrize(("n_predictions", "n_truths"), [(2, 1), (1, 2), (0, 0)])
def test_coverage_rejects_unpaired_or_empty_test_sets(prediction_and_truth, n_predictions, n_truths):
    pred, truth = prediction_and_truth
    calibrator = ConformalTrajectoryCalibrator()
    calibrator.fit_calibration_scores([pred] * 10, [truth] * 10)

    with pytest.raises(ValueError, match="test"):
        calibrator.evaluate_test_coverage([pred] * n_predictions, [truth] * n_truths)


def test_empty_refit_preserves_existing_calibration(prediction_and_truth):
    pred, truth = prediction_and_truth
    calibrator = ConformalTrajectoryCalibrator()
    q = calibrator.fit_calibration_scores([pred] * 10, [truth] * 10)

    with pytest.raises(ValueError, match="calibration"):
        calibrator.fit_calibration_scores([], [])

    report = calibrator.evaluate_test_coverage([pred], [truth])
    assert report.conformal_quantile_q == q
    assert report.n_calibration_samples == 10
