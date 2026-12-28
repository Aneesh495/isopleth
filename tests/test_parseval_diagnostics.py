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
        detrended=series-np.polyval(np.polyfit(t,series,1), t)
        self.assertAlmostEqual(float(result.power_spectral_density.sum()/n), float(np.mean(detrended**2)), places=12)

    def test_constant_baseline_is_not_oscillatory_drift(self):
        result = ConservationDriftPowerSpectrum.analyze_drift_series(np.full(9, 7.0), dt=.25)
        np.testing.assert_array_equal(result.power_spectral_density, np.zeros(5))
        self.assertEqual(result.peak_resonance_frequency, 0.0)
        self.assertEqual(result.oscillatory_drift_fraction, 0.0)

    def test_linear_fit_removes_intercept_and_two_point_trend(self):
        t = np.arange(8) * .25
        result = ConservationDriftPowerSpectrum.analyze_drift_series(7 + 2*t, dt=.25)
        self.assertAlmostEqual(result.secular_drift_rate, 2.)
        np.testing.assert_allclose(result.power_spectral_density, 0., atol=1e-28)
        self.assertEqual(result.peak_resonance_frequency, 0.)
        two = ConservationDriftPowerSpectrum.analyze_drift_series([7., 9.], dt=.25)
        self.assertEqual(two.secular_drift_rate, 8.)
        np.testing.assert_array_equal(two.power_spectral_density, [0., 0.])

    def test_drift_psd_is_invariant_to_additive_offset(self):
        t = np.arange(17) * .125
        signal = 2*t + np.sin(2*np.pi*3*np.arange(17)/17)
        a = ConservationDriftPowerSpectrum.analyze_drift_series(signal, .125)
        b = ConservationDriftPowerSpectrum.analyze_drift_series(signal + 100., .125)
        np.testing.assert_allclose(a.power_spectral_density, b.power_spectral_density, atol=1e-11)
        self.assertAlmostEqual(a.oscillatory_drift_fraction, b.oscillatory_drift_fraction, places=12)

    def test_invalid_drift_input_is_rejected(self):
        for series, dt in (([], .1), ([[1., 2.]], .1), ([np.nan], .1), ([1., 2.], 0.), ([1., 2.], np.inf)):
            with self.assertRaises(ValueError):
                ConservationDriftPowerSpectrum.analyze_drift_series(series, dt)
