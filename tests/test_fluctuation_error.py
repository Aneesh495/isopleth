import unittest
import numpy as np
from isopleth import spectral_energy

class FluctuationErrorTests(unittest.TestCase):
    def test_background_hides_reversal(self):
        x=np.array([-1.,1.,-1.,1.])
        a=np.stack([100+x,500+x]); b=np.stack([100-x,502-x])
        r=spectral_energy.spatial_fluctuation_error(a,b,spatial_ndim=1)
        self.assertLess(r["relative_l2"],.01)
        self.assertAlmostEqual(r["fluctuation_relative_l2"],2.)
        self.assertAlmostEqual(r["mean_bias_mse"],2.)
        self.assertAlmostEqual(r["fluctuation_mse"],4.)
        self.assertAlmostEqual(r["mse"],6.)
        self.assertIsNone(spectral_energy.spatial_fluctuation_error(np.ones((2,3)),np.zeros((2,3)),spatial_ndim=1)["fluctuation_relative_l2"])
    def test_independent_spatial_slices(self):
        rng=np.random.default_rng(63)
        for _ in range(24):
            a,b=rng.normal(size=(2,3,4,5))
            r=spectral_energy.spatial_fluctuation_error(a,b,spatial_ndim=2)
            bias=[]; fluct=[]; reference=[]
            for x,y in zip(a.reshape(-1,20),b.reshape(-1,20)):
                d=y-x
                bias.append(d.mean()**2);fluct.extend((d-d.mean())**2)
                reference.extend((x-x.mean())**2)
            self.assertAlmostEqual(r["mean_bias_mse"],np.mean(bias))
            self.assertAlmostEqual(r["fluctuation_mse"],np.mean(fluct))
            self.assertAlmostEqual(r["fluctuation_relative_l2"],np.sqrt(np.mean(fluct)/np.mean(reference)))
            self.assertAlmostEqual(r["mse"],np.mean((a-b)**2))
        with self.assertRaises(ValueError):spectral_energy.spatial_fluctuation_error([1],[2],spatial_ndim=2)
