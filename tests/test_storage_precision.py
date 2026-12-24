"""Quantization controls use exact dyadic trajectories, not rounded references."""
import unittest
import numpy as np
from isopleth.storage_precision import encode_trajectory

class StoragePrecisionTests(unittest.TestCase):
    def test_high_offset_motion_is_lost_only_by_narrowing(self):
        delta = np.array([0, 1, 2, -1, 0], dtype=np.float64) / 1024
        reference = (2**24 + delta)[:, None, None]
        narrow, audit = encode_trajectory(reference, "float32")
        wide, exact = encode_trajectory(reference, "float64")
        self.assertEqual(narrow.dtype, np.float32)
        self.assertEqual(wide.dtype, np.float64)
        self.assertEqual(audit["lost_nonzero_temporal_deltas"], 4)
        self.assertEqual(audit["nonzero_temporal_deltas"], 4)
        self.assertGreater(audit["max_abs_quantization_error"], 0)
        self.assertEqual(exact["lost_nonzero_temporal_deltas"], 0)
        self.assertEqual(exact["max_abs_quantization_error"], 0)
        np.testing.assert_array_equal(np.diff(wide, axis=0).ravel(), np.diff(delta))

    def test_zero_origin_and_invalid_inputs(self):
        reference = np.arange(8, dtype=np.float64).reshape(2, 1, 4) / 1024
        _, audit = encode_trajectory(reference, "float32")
        self.assertEqual(audit["lost_nonzero_temporal_deltas"], 0)
        for bad in ("float16", "int32"):
            with self.assertRaises(ValueError):
                encode_trajectory(reference, bad)
        with self.assertRaises(ValueError):
            encode_trajectory(np.array([[[np.inf]]]), "float64")
        with self.assertRaises(ValueError):
            encode_trajectory(np.array([[[1e300]]]), "float32")
