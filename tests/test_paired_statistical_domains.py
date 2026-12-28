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
        statistic = .02 / ((float(np.std(a,ddof=1)) + 1e-15) / np.sqrt(len(a)))
        expected = float(stats.t.sf(statistic, df=len(a)-1))
        self.assertGreater(expected,0)
        self.assertGreater(lower,0)
        self.assertAlmostEqual(lower / expected,1.0,places=10)
        self.assertAlmostEqual(upper / expected,1.0,places=10)
