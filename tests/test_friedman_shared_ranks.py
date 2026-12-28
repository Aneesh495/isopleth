"""Independent complete-data Friedman tie-correction and paired rank-phase timing."""
import unittest
import warnings
from statistics import median
from time import perf_counter
import numpy as np
from scipy import stats
from isopleth.evaluation.statistical_testing import _ranked_friedman


def legacy(arr):
    ranks = np.asarray([stats.rankdata(row) for row in arr])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f = stats.friedmanchisquare(*arr.T)
    return ranks, float(f.statistic), float(f.pvalue)


class SharedFriedmanRanks(unittest.TestCase):
    def test_shared_ranks_match_independent_scipy_tie_correction(self):
        rng = np.random.default_rng(143526)
        for n in (2, 3, 9, 33):
            for k in (3, 4, 7, 12):
                for support in (1, 2, 3, 11):
                    arr = rng.integers(0, support, size=(n, k)).astype(float)
                    ranks, f, p = _ranked_friedman(arr)
                    ref, rf, rp = legacy(arr)
                    np.testing.assert_array_equal(ranks, ref)
                    np.testing.assert_allclose([f, p], [rf, rp], rtol=1e-12, atol=1e-12, equal_nan=True)

    def test_rank_and_omnibus_phase_paired_workload(self):
        rng = np.random.default_rng(143527)
        arr = rng.integers(0, 19, size=(4096, 12)).astype(float)
        timings = {False: [], True: []}
        for i in range(5):
            results = {}
            for fast in (False, True) if i % 2 == 0 else (True, False):
                start = perf_counter()
                results[fast] = (_ranked_friedman if fast else legacy)(arr)
                timings[fast].append((perf_counter() - start) * 1000)
            np.testing.assert_array_equal(results[True][0], results[False][0])
            np.testing.assert_allclose(results[True][1:], results[False][1:], rtol=1e-12, atol=1e-12)
        print(f"Friedman rank+omnibus 4096x12 separate={median(timings[False]):.3f}ms shared={median(timings[True]):.3f}ms (excludes unchanged Wilcoxon tests)")
