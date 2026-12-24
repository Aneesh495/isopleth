"""Exact one-sided energy controls; direct spatial norm is independent oracle."""
import unittest
import numpy as np
from isopleth.spectral_energy import real_fft_power

class ParsevalEnergyTests(unittest.TestCase):
    def test_odd_even_and_dc_nyquist(self):
        rng = np.random.default_rng(2335)
        for n in range(3, 66):
            x = np.arange(n)
            for u in (np.ones(n), np.cos(2*np.pi*x/n),
                      np.cos(2*np.pi*(n//2)*x/n), rng.normal(size=n)):
                power = real_fft_power(u)
                self.assertAlmostEqual(float(power.sum()), float(np.mean(u**2)), places=12)
    def test_batch_axis_and_length_one(self):
        u = np.array([[3.], [-4.]])
        np.testing.assert_array_equal(real_fft_power(u), [[9.], [16.]])
        u = np.array([[1., -1., 1., -1.], [1., 2., 3., 4.]])
        np.testing.assert_allclose(real_fft_power(u).sum(axis=-1), np.mean(u**2, axis=-1))

class IntegrationTests(unittest.TestCase):
    def test_independent_ratio_equal_energy_different_frequency(self):
        # Load verifier standalone: it deliberately has no model dependency.
        import importlib.util
        import sys
        from pathlib import Path
        path = Path(__file__).resolve().parents[1] / 'src/isopleth/evaluation/independent_check.py'
        spec = importlib.util.spec_from_file_location('_standalone_spectral_verifier', path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            x = np.arange(32)
            dc = np.ones((1, 1, 32))
            interior = (np.sqrt(2)*np.cos(2*np.pi*x/32))[None, None, :]
            result = module.IndependentTrajectoryVerifier(enforce_positivity=False).verify_arrays(interior, dc)
            self.assertAlmostEqual(result.spectral_energy_ratio, 1.0, places=12)
        finally:
            sys.modules.pop(spec.name, None)
