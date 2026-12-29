"""Native paired statistical contracts and nonzero representable tail."""
import unittest
import numpy as np
from scipy import stats
from isopleth.evaluation.statistical_testing import PairwiseEquivalenceTester, PermutationSignificanceTester

class PairedStatisticsDomain(unittest.TestCase):
    def test_equivalence_and_permutation_require_matching_finite_nonempty_vectors(self):
        test = PermutationSignificanceTester(32, seed=42)
        for a, b in [([1., 2., 3.], [1.]), ([[1., 2.]], [[1., 2.]]),
                     ([1., np.nan], [1., 2.]), ([], [])]:
            for method in (PairwiseEquivalenceTester.test_equivalence, test.test_paired_difference):
                with self.subTest(method=method.__name__, a=a, b=b), self.assertRaises(ValueError):
                    method(a, b)

    def test_equivalence_uses_nonzero_survival_tail(self):
        a = np.array([-.01, .01] * 32)
        b = np.zeros(len(a))
        equivalent, lower, upper = PairwiseEquivalenceTester.test_equivalence(a,b, equivalence_margin=.02)
        self.assertTrue(equivalent)
        statistic = .02 / (float(np.std(a,ddof=1)) / np.sqrt(len(a)))
        expected = float(stats.t.sf(statistic, df=len(a)-1))
        self.assertGreater(expected,0)
        self.assertGreater(lower,0)
        self.assertAlmostEqual(lower / expected,1.0,places=10)
        self.assertAlmostEqual(upper / expected,1.0,places=10)

    def test_tost_is_invariant_under_changes_of_error_units(self):
        # The reference t statistic is calculated at a benign dimensionless
        # scale; multiplying both inputs and the equivalence margin by any
        # positive factor must not change the decision or p-values.
        base = np.array([-.01, .01] * 32)
        t = .02 / (float(np.std(base, ddof=1)) / np.sqrt(base.size))
        expected = float(stats.t.sf(t, df=base.size - 1))
        for scale in (1., 1e-12, 1e-100, 1e-200, 1e100, 1e200):
            with self.subTest(scale=scale):
                equivalent, lower, upper = PairwiseEquivalenceTester.test_equivalence(
                    base * scale, np.zeros(base.size), .02 * scale)
                self.assertTrue(equivalent)
                self.assertAlmostEqual(lower / expected, 1., places=10)
                self.assertAlmostEqual(upper / expected, 1., places=10)

    def test_tost_degenerate_constant_samples_have_explicit_boundary_limits(self):
        for scale in (1e-200, 1., 1e200):
            margin = 0.25 * scale
            for mean, expected in (
                    (0., (True, 0., 0.)),
                    (-margin, (False, .5, 0.)),
                    (margin, (False, 0., .5)),
                    (-2 * margin, (False, 1., 0.)),
                    (2 * margin, (False, 0., 1.))):
                with self.subTest(scale=scale, mean=mean):
                    self.assertEqual(PairwiseEquivalenceTester.test_equivalence(
                        [mean] * 8, [0.] * 8, margin), expected)

    def test_tost_refuses_invalid_margin_and_alpha(self):
        for margin in (0., -1., np.inf, np.nan):
            with self.subTest(margin=margin), self.assertRaises(ValueError):
                PairwiseEquivalenceTester.test_equivalence([1., 2.], [0., 0.], margin)
        for alpha in (0., 1., -1., np.inf, np.nan):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                PairwiseEquivalenceTester.test_equivalence([1., 2.], [0., 0.], alpha=alpha)
