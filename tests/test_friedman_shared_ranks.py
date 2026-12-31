"""Independent complete-data Friedman tie-correction and paired rank-phase timing."""
import unittest
import math
import warnings
from statistics import median
from time import perf_counter
import numpy as np
from scipy import stats
from fractions import Fraction
from isopleth.evaluation.statistical_testing import _ranked_friedman


def legacy(arr):
    ranks = np.asarray([stats.rankdata(row) for row in arr])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f = stats.friedmanchisquare(*arr.T)
    return ranks, float(f.statistic), float(f.pvalue)


def exact_centered(arr):
    # Literal pair counts, not rankdata, yield twice each average rank.
    n,k=arr.shape
    rows=[[2*sum(v<w for v in row)+sum(v==w for v in row)+1-(k+1)
           for w in row] for row in arr]
    d=sum(v*v for row in rows for v in row)
    if not d:
        return math.nan
    column=[sum(row[j] for row in rows) for j in range(k)]
    return float(Fraction((k-1)*sum(v*v for v in column),d))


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
                    reference = exact_centered(arr)
                    if math.isnan(reference):
                        # SciPy's uncentered subtraction can yield infinity
                        # rather than NaN when every within-row rank is tied.
                        self.assertTrue(math.isnan(f) and math.isnan(p))
                    else:
                        np.testing.assert_allclose([f,p], [reference,stats.chi2.sf(reference,k-1)],
                                                   rtol=1e-14,atol=1e-14)
                        np.testing.assert_allclose([f,p],[rf,rp],rtol=1e-10,atol=1e-10)

    def test_all_tied_models_are_not_significant(self):
        from isopleth.evaluation.statistical_testing import MultiModelStatisticalRanker
        report=MultiModelStatisticalRanker.rank_models(np.ones((33,12)),[str(i) for i in range(12)])
        self.assertTrue(math.isnan(report.friedman_statistic))
        self.assertTrue(math.isnan(report.friedman_p_value))
        self.assertFalse(report.is_globally_significant)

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
            # The old formula subtracts O(n*k) terms, with cancellation.
            # Check the centered result against a literal exact rational
            # oracle outside the timed phases, and bound the legacy difference.
            ref=exact_centered(arr)
            np.testing.assert_allclose(results[True][1:], [ref,stats.chi2.sf(ref,11)],rtol=1e-14,atol=1e-14)
            np.testing.assert_allclose(results[True][1:], results[False][1:], rtol=1e-10, atol=1e-10)
        print(f"Friedman rank+omnibus 4096x12 separate={median(timings[False]):.3f}ms shared={median(timings[True]):.3f}ms (excludes unchanged Wilcoxon tests)")

    def test_wilcoxon_preserves_rank_order_of_overflowing_finite_differences(self):
        from itertools import product
        from isopleth.evaluation.statistical_testing import MultiModelStatisticalRanker

        left = np.array([1.75e308, 1.70e308, 1.65e308, 1.60e308, 1.55e308,
                         -1.50e308, -1.45e308, -1.40e308])
        right = -left
        exact = [Fraction.from_float(float(a)) - Fraction.from_float(float(b))
                 for a, b in zip(left, right)]
        ranks = [1 + sum(abs(other) < abs(value) for other in exact) for value in exact]
        observed = sum(rank for rank, value in zip(ranks, exact) if value > 0)
        total = sum(ranks)
        extreme = min(observed, total - observed)
        # Enumerate all fair sign assignments directly, not SciPy's ranker.
        tails = sum(min(score, total - score) <= extreme
                    for signs in product((0, 1), repeat=len(ranks))
                    for score in [sum(rank * sign for rank, sign in zip(ranks, signs))])
        expected = tails / (2 ** len(ranks))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            report = MultiModelStatisticalRanker.rank_models(
                np.column_stack((left, right)), ["a", "b"])
        self.assertEqual(report.pairwise_p_values[("a", "b")], expected)

        # Mixed extreme and subnormal magnitudes, ties and zeros. An
        # independently constructed signed ordinal vector preserves the ranks.
        tiny = np.nextafter(0.0, 1.0)
        left = np.array([1.7e308, -1.7e308, 1.6e308, tiny, -2*tiny, 0.0, 1.0])
        right = np.array([-1.7e308, 1.7e308, -1.5e308, 0.0, 0.0, 0.0, 0.0])
        exact = [Fraction.from_float(float(a)) - Fraction.from_float(float(b))
                 for a, b in zip(left, right)]
        magnitudes = sorted({abs(value) for value in exact if value})
        ordinal = np.array([(1 if value > 0 else -1) * (magnitudes.index(abs(value)) + 1)
                            if value else 0 for value in exact], dtype=float)
        report = MultiModelStatisticalRanker.rank_models(
            np.column_stack((left, right)), ["a", "b"])
        self.assertEqual(report.pairwise_p_values[("a", "b")],
                         float(stats.wilcoxon(ordinal, alternative="two-sided").pvalue))

        rng = np.random.default_rng(544)
        for _ in range(16):
            a, b = rng.normal(size=(2, 24))
            report = MultiModelStatisticalRanker.rank_models(
                np.column_stack((a, b)), ["a", "b"])
            self.assertEqual(report.pairwise_p_values[("a", "b")],
                             float(stats.wilcoxon(a, b, alternative="two-sided").pvalue))
