"""Actual diagnostics integration: sinusoidal energy and PSD mass."""
import unittest
import numpy as np
from isopleth.evaluation.diagnostics import SpectralDissipationAnalyzer, ConservationDriftPowerSpectrum

class DiagnosticsParsevalTests(unittest.TestCase):
    def test_wave_energy(self):
        for n in (31, 32):
            x = np.arange(n)/n
            u = np.cos(2*np.pi*x)
            result = SpectralDissipationAnalyzer().compute_spectrum_1d(u)
            self.assertAlmostEqual(result.total_kinetic_energy, .25, places=12)
            self.assertAlmostEqual(result.enstrophy, np.pi**2, places=10)
    def test_rectangular_radial_energy_includes_dc_and_corners(self):
        y,x=np.mgrid[:8,:17]
        u=2+np.cos(2*np.pi*x/17)+(-1.)**y
        result=SpectralDissipationAnalyzer(2.).compute_spectrum_2d(u)
        self.assertAlmostEqual(float(result.energy_spectrum.sum()),.5*np.mean(u*u),places=12)
        self.assertAlmostEqual(result.total_kinetic_energy,.5*np.mean(u*u),places=12)
        self.assertAlmostEqual(result.enstrophy,.25*np.pi**2+.5*(4*np.pi)**2,places=10)
    def test_detrended_psd_reconstructs_energy(self):
        n=33
        t=np.arange(n)*.01
        series=.01*t+np.sin(2*np.pi*3*np.arange(n)/n)
        result=ConservationDriftPowerSpectrum.analyze_drift_series(series)
        detrended=series-np.polyfit(t,series,1)[0]*t
        self.assertAlmostEqual(float(result.power_spectral_density.sum()/n), float(np.mean(detrended**2)), places=12)
