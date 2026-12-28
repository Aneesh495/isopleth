"""Tests for non-parametric statistical hypothesis testing and multi-model ranking."""

from __future__ import annotations

import numpy as np
import pytest

from isopleth.evaluation.statistical_testing import (
    BootstrapMetricEstimator,
    MultiModelRankReport,
    MultiModelStatisticalRanker,
    PairwiseEquivalenceTester,
    PermutationSignificanceTester,
)


def test_multi_model_statistical_ranker() -> None:
    rng = np.random.default_rng(42)
    # 30 seeds, 3 models with distinct means
    m1 = rng.normal(loc=0.05, scale=0.01, size=(30, 1))
    m2 = rng.normal(loc=0.10, scale=0.01, size=(30, 1))
    m3 = rng.normal(loc=0.15, scale=0.01, size=(30, 1))
    err_mat = np.hstack([m1, m2, m3])

    report = MultiModelStatisticalRanker.rank_models(
        error_matrix=err_mat,
        model_names=["ModelA", "ModelB", "ModelC"],
        alpha=0.05,
    )

    assert isinstance(report, MultiModelRankReport)
    assert report.is_globally_significant is True
    assert report.average_ranks["ModelA"] < report.average_ranks["ModelC"]


def test_pairwise_equivalence_tester() -> None:
    rng = np.random.default_rng(123)
    # Errors differ by only 0.001 on average, well within margin 0.05
    err_a = rng.normal(loc=0.05, scale=0.01, size=40)
    err_b = err_a + rng.normal(loc=0.001, scale=0.002, size=40)

    is_equiv, p1, p2 = PairwiseEquivalenceTester.test_equivalence(
        err_a, err_b, equivalence_margin=0.05, alpha=0.05
    )
    assert is_equiv is True
    assert p1 < 0.05
    assert p2 < 0.05


def test_bootstrap_metric_estimator() -> None:
    estimator = BootstrapMetricEstimator(num_resamples=500, seed=42)
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    mean, lower, upper = estimator.estimate_mean_ci(vals, confidence_level=0.90)

    assert mean == pytest.approx(3.0)
    assert lower <= mean <= upper


def test_permutation_significance_tester() -> None:
    tester = PermutationSignificanceTester(num_permutations=1000, seed=99)
    err_a = [0.10, 0.12, 0.09, 0.11, 0.13, 0.10, 0.12, 0.09, 0.11, 0.14]
    err_b = [0.50, 0.48, 0.52, 0.49, 0.51, 0.50, 0.48, 0.52, 0.49, 0.53]

    mean_diff, p_val = tester.test_paired_difference(err_a, err_b)
    assert mean_diff < 0.0
    assert p_val < 0.01


@pytest.mark.parametrize(
    ("raw", "adjusted", "significant"),
    [
        ([0.020, 0.030, 0.040], [0.060, 0.060, 0.060], [False, False, False]),
        ([0.001, 0.029, 0.031], [0.003, 0.058, 0.058], [True, False, False]),
        ([0.010, 0.021, 0.043], [0.030, 0.042, 0.043], [True, True, True]),
    ],
)
def test_holm_adjustments_respect_the_first_failed_step(
    monkeypatch, raw, adjusted, significant
) -> None:
    from types import SimpleNamespace

    from isopleth.evaluation import statistical_testing

    # Control the pairwise p-values to test the correction, not SciPy's Wilcoxon test.
    baseline_order = iter([raw[2], raw[0], raw[1]])
    monkeypatch.setattr(
        statistical_testing.stats, "wilcoxon",
        lambda *args, **kwargs: SimpleNamespace(pvalue=next(baseline_order)),
    )
    errors = np.asarray([[1, 3, 2], [2, 3, 1], [3, 1, 2]])
    report = MultiModelStatisticalRanker.rank_models(errors, ["a", "b", "c"])
    ascending = [("a", "c"), ("b", "c"), ("a", "b")]
    assert [report.pairwise_p_values[pair] for pair in ascending] == pytest.approx(adjusted)
    assert [report.pairwise_significant[pair] for pair in ascending] == significant


def test_ranker_refuses_missing_scores_in_paired_data() -> None:
    scores = np.array([[1, 2, 3], [2, np.nan, 1], [3, 1, 2]])
    with pytest.raises(ValueError, match="finite"):
        MultiModelStatisticalRanker.rank_models(scores, ["a", "b", "c"])

def test_chunked_resampling_preserves_exact_draws_and_rng_state(monkeypatch) -> None:
    from isopleth.evaluation import statistical_testing as module

    monkeypatch.setattr(module, "_RESAMPLE_MAX_ELEMENTS", 63)
    for n in (1, 7, 17, 64, 129):
        for draws in (1, 9, 37):
            arr = np.random.default_rng(n).standard_normal(n)
            other = np.random.default_rng(n + 1).standard_normal(n)
            baseline = np.random.default_rng(73)
            bootstrap = BootstrapMetricEstimator(draws, 73)
            for _ in range(3):
                indexes = baseline.integers(0, n, size=(draws, n))
                means = np.mean(arr[indexes], axis=1)
                lo, hi = np.percentile(means, [100.0 * ((1.0 - 0.95) / 2.0), 100.0 * (1.0 - (1.0 - 0.95) / 2.0)])
                assert bootstrap.estimate_mean_ci(arr) == (float(arr.mean()), float(lo), float(hi))
            assert bootstrap.rng.bit_generator.state == baseline.bit_generator.state

            baseline = np.random.default_rng(42)
            permutation = PermutationSignificanceTester(draws, 42)
            diff = arr - other
            for _ in range(3):
                signs = baseline.choice([-1.0, 1.0], size=(draws, n))
                values = np.abs(np.mean(signs * diff[None, :], axis=1))
                want = float(np.mean(values >= abs(float(diff.mean()))))
                assert permutation.test_paired_difference(arr, other) == (float(diff.mean()), want)
            assert permutation.rng.bit_generator.state == baseline.bit_generator.state


def test_native_resampling_memory_and_whole_path_comparison() -> None:
    import time
    import tracemalloc
    from isopleth.evaluation import statistical_testing as module

    arr = np.random.default_rng(510).standard_normal(4096)
    other = np.zeros_like(arr)
    draws = 1025
    def old_boot():
        rng = np.random.default_rng(81)
        idx = rng.integers(0, arr.size, size=(draws, arr.size))
        values = np.mean(arr[idx], axis=1)
        lo, hi = np.percentile(values, [100.0 * ((1.0 - 0.95) / 2.0), 100.0 * (1.0 - (1.0 - 0.95) / 2.0)])
        return float(arr.mean()), float(lo), float(hi)
    def new_boot():
        return BootstrapMetricEstimator(draws, 81).estimate_mean_ci(arr)
    def old_perm():
        rng = np.random.default_rng(81)
        signs = rng.choice([-1.0, 1.0], size=(draws, arr.size))
        stat = np.abs(np.mean(signs * arr[None, :], axis=1))
        return float(arr.mean()), float(np.mean(stat >= abs(float(arr.mean()))))
    def new_perm():
        return PermutationSignificanceTester(draws, 81).test_paired_difference(arr, other)

    for name, old, new in (("bootstrap", old_boot, new_boot), ("permutation", old_perm, new_perm)):
        expected = old()
        assert expected == new()
        times, peaks = [[], []], [[], []]
        for rep in range(3):
            for side in ((0, 1) if rep % 2 == 0 else (1, 0)):
                tracemalloc.start()
                start = time.perf_counter()
                result = (old, new)[side]()
                times[side].append((time.perf_counter() - start) * 1000)
                peaks[side].append(tracemalloc.get_traced_memory()[1])
                tracemalloc.stop()
                assert result == expected
        assert max((end - start) * arr.size for start, end in module._resample_rows(draws, arr.size)) <= module._RESAMPLE_MAX_ELEMENTS
        print(f"RESAMPLE {name}: matrix elements {draws * arr.size} -> {module._RESAMPLE_MAX_ELEMENTS}, "
              f"peak traced bytes {min(peaks[0])} -> {min(peaks[1])}, "
              f"paired median {np.median(times[0]):.3f} -> {np.median(times[1]):.3f} ms")
