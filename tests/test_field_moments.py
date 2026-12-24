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
