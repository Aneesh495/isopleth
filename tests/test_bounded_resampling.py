import unittest
from unittest import mock
import numpy as np
from isopleth.evaluation.statistical_testing import BootstrapMetricEstimator, PermutationSignificanceTester


class BoundedResamplingTests(unittest.TestCase):
    def test_chunked_resampling_preserves_exact_draws_and_rng_state(self) -> None:
        from isopleth.evaluation import statistical_testing as module
    
        self.enterContext(mock.patch.object(module, "_RESAMPLE_MAX_ELEMENTS", 63))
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

    def test_native_resampling_memory_and_whole_path_comparison(self) -> None:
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

    def test_bootstrap_large_finite_values_preserve_mean_and_quantiles(self) -> None:
        limit = np.finfo(np.float64).max
        for sign in (-1.0, 1.0):
            value = sign * limit * 0.75
            result = BootstrapMetricEstimator(37, 91).estimate_mean_ci([value, value])
            self.assertEqual(result, (value, value, value))
        # Identical random draws in a safe range independently give the expected
        # result, including interpolated percentile endpoints of mixed signs.
        safe = np.array([-0.75, -0.5, 0.5, 0.75])
        baseline = BootstrapMetricEstimator(97, 113)
        actual = BootstrapMetricEstimator(97, 113)
        expected = np.asarray(baseline.estimate_mean_ci(safe))
        observed = np.asarray(actual.estimate_mean_ci(safe * limit))
        self.assertTrue(np.isfinite(observed).all())
        np.testing.assert_allclose(observed / limit, expected, rtol=2e-15, atol=2e-15)
        self.assertEqual(actual.rng.bit_generator.state, baseline.rng.bit_generator.state)


    def test_joint_bootstrap_endpoints_match_separate_calls_bit_for_bit(self) -> None:
        from isopleth.evaluation import statistical_testing as module
        for n in (1, 7, 33, 257):
            for draws in (1, 13, 257, 1025):
                for confidence in (0.5, 0.9, 0.95, 0.99):
                    arr = np.random.default_rng(n).normal(size=n)
                    if n == 33:
                        arr = np.rint(arr * 2) / 2  # rank ties
                    expected_rng = np.random.default_rng(271)
                    indexes = expected_rng.integers(0, n, size=(draws, n))
                    means = np.mean(arr[indexes], axis=1)
                    alpha = 1.0 - confidence
                    expected = np.asarray([
                        float(np.mean(arr)),
                        float(np.percentile(means, 100.0 * (alpha / 2.0))),
                        float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0))),
                    ])
                    actual = BootstrapMetricEstimator(draws, 271)
                    with mock.patch.object(module.np, "percentile", wraps=np.percentile) as percentile:
                        result = np.asarray(actual.estimate_mean_ci(arr, confidence))
                    np.testing.assert_array_equal(result.view(np.uint64), expected.view(np.uint64))
                    self.assertEqual(percentile.call_count, 1)
                    self.assertTrue(percentile.call_args.kwargs["overwrite_input"])
                    self.assertEqual(actual.rng.bit_generator.state, expected_rng.bit_generator.state)

    def test_joint_percentile_scratch_memory(self) -> None:
        import tracemalloc
        data = np.random.default_rng(81).normal(size=262144)
        qs = [2.5, 97.5]
        tracemalloc.start()
        old = np.asarray([np.percentile(data, q) for q in qs])
        old_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        scratch = data.copy()
        tracemalloc.start()
        new = np.percentile(scratch, qs, overwrite_input=True)
        new_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        np.testing.assert_array_equal(old.view(np.uint64), new.view(np.uint64))
        print(f"JOINT ENDPOINTS: two scalar calls -> one private-array call; "
              f"native selection peak traced bytes {old_peak} -> {new_peak}")
