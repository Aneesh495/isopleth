"""Deterministic numerical oracle for streamed physical-field normalization."""
from fractions import Fraction
import unittest
import numpy as np

from isopleth.moments import FieldMoments


class FieldMomentsTests(unittest.TestCase):
    def test_large_offsets_and_unequal_chunk_boundaries(self):
        for offset in (0, 10**8, 10**12, 10**15):
            for seed in range(12):
                rng = np.random.default_rng(seed)
                values = rng.integers(-8, 9, size=97).tolist()
                ref_mean = Fraction(sum(values), len(values))
                ref_var = Fraction(sum(v*v for v in values), len(values)) - ref_mean**2
                values = np.array(values, dtype=np.float64) + offset
                for chunks in ([values], [values[:1], values[1:20], values[20:]], [values[20:], values[:20]]):
                    stat = FieldMoments()
                    for chunk in chunks:
                        stat.update(chunk)
                    self.assertAlmostEqual(stat.variance, float(ref_var), places=11)
                    self.assertAlmostEqual(stat.mean, float(offset + ref_mean), delta=max(1e-14, 2*abs(np.spacing(float(offset + ref_mean)))))
                    self.assertEqual((stat.minimum, stat.maximum), (values.min(), values.max()))

    def test_float32_nearly_constant_physical_field(self):
        values = np.array([50. + (-1)**i/1024 for i in range(64)], dtype=np.float32)
        m = FieldMoments()
        m.update(values[:13])
        m.update(values[13:])
        self.assertEqual(m.mean, 50.0)
        self.assertAlmostEqual(m.variance, 1/1024**2, places=15)

    def test_empty_and_nonfinite_inputs_rejected(self):
        stat = FieldMoments()
        for values in ([], [0., np.inf], [np.nan]):
            with self.assertRaises(ValueError):
                stat.update(np.array(values))
        self.assertEqual(stat.count, 0)


class ScaleInvariantVerificationTests(unittest.TestCase):
    def verifier(self):
        # The independent checker itself has no neural-network dependency.
        import importlib.util
        import sys
        from pathlib import Path
        source = Path(__file__).resolve().parents[1] / "src/isopleth/evaluation/independent_check.py"
        spec = importlib.util.spec_from_file_location("isopleth_independent_test", source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module.IndependentTrajectoryVerifier(enforce_positivity=False)

    def test_fixed_relative_error_cannot_disappear_at_tiny_scale(self):
        verifier = self.verifier()
        for scale in (1., 1e-15, 1e-30, 1e-150):
            actual = np.full((1, 2, 3), scale)
            result = verifier.verify_arrays(2*actual, actual)
            with self.subTest(scale=scale):
                self.assertFalse(result.passed_all_gates)
                self.assertAlmostEqual(
                    result.relative_l2_scale_diagnostic["mean_unfloored_relative_l2"], 1.
                )
        clean = verifier.verify_arrays(actual, actual)
        self.assertTrue(clean.passed_all_gates)

    def test_zero_reference_mismatch_is_not_a_small_error(self):
        verifier = self.verifier()
        actual = np.zeros((1, 2, 3))
        clean = verifier.verify_arrays(actual, actual)
        self.assertTrue(clean.passed_all_gates)
        self.assertIsNone(clean.relative_l2_scale_diagnostic["mean_unfloored_relative_l2"])
        bad = verifier.verify_arrays(actual + 1e-30, actual)
        self.assertFalse(bad.passed_all_gates)
        self.assertEqual(bad.relative_l2_scale_diagnostic["zero_reference_mismatches"], 1)


    def test_large_but_representable_ratio_is_not_lost_to_squared_underflow(self):
        verifier = self.verifier()
        result = verifier.verify_arrays(np.ones((1,2,3)), np.full((1,2,3), 1e-200))
        diagnostic = result.relative_l2_scale_diagnostic
        self.assertFalse(result.passed_all_gates)
        self.assertEqual(diagnostic["unrepresentable_ratios"], 0)
        self.assertAlmostEqual(diagnostic["mean_unfloored_relative_l2"] / 1e200, 1.)
