"""Exercise the actual generator and HDF5 codec in the pinned CPU workflow."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import h5py
from isopleth.data.generators import GeneratorJobConfig, TrajectoryGenerator

class HDF5PrecisionTests(unittest.TestCase):
    def test_actual_burgers_storage_precision_and_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            args = dict(regime_name="burgers_1d", num_trajectories=1, num_timesteps=3,
                        resolution=(16,), dt=.005, output_dir=folder, seed=17)
            narrow, _ = TrajectoryGenerator(GeneratorJobConfig(**args)).generate_burgers_dataset()
            wide, _ = TrajectoryGenerator(GeneratorJobConfig(**args, storage_precision="float64")).generate_burgers_dataset()
            self.assertNotEqual(narrow, wide)
            with h5py.File(narrow) as a, h5py.File(wide) as b:
                x, y = a["states"], b["states"]
                self.assertEqual(x.dtype, np.float32)
                self.assertEqual(y.dtype, np.float64)
                np.testing.assert_array_equal(x[:], y[:].astype(np.float32))
                self.assertEqual(y.attrs["max_abs_quantization_error"], 0)
                self.assertEqual(y.attrs["lost_nonzero_temporal_deltas"], 0)
                self.assertGreaterEqual(x.attrs["max_abs_quantization_error"], 0)
                self.assertEqual(x.attrs["storage_precision"], "float32")
