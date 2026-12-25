"""Independent energy conservation and full frequency moment controls."""
import unittest
import numpy as np
from isopleth.spectral_energy import radial_kinetic_energy

class RadialEnergyTests(unittest.TestCase):
    def test_full_support_and_exact_moment(self):
        rng=np.random.default_rng(423)
        for ny,nx in [(1,4),(2,3),(3,7),(7,3),(8,8),(8,17),(17,8),(32,32),(31,47)]:
            y,x=np.mgrid[:ny,:nx]
            for length in (.5,1.,2.,3.):
                for u in (np.ones((ny,nx)),np.cos(2*np.pi*x/nx),(-1.)**(x+y),rng.normal(size=(ny,nx))):
                    k,mass,grad=radial_kinetic_energy(u,length)
                    self.assertAlmostEqual(float(mass.sum()),.5*float(np.mean(u*u)),places=12)
                    kx=np.fft.fftfreq(nx,d=length/nx)
                    ky=np.fft.fftfreq(ny,d=length/ny)
                    h=np.fft.fft2(u)
                    dx=np.fft.ifft2(2j*np.pi*kx[None,:]*h)
                    dy=np.fft.ifft2(2j*np.pi*ky[:,None]*h)
                    np.testing.assert_allclose(grad,.5*np.mean(abs(dx)**2+abs(dy)**2),rtol=1e-12,atol=1e-12)
                    self.assertEqual(k[0],0)
    def test_rectangular_transpose_and_vector_fields(self):
        rng=np.random.default_rng(2)
        u=rng.normal(size=(2,7,15)); v=rng.normal(size=u.shape)
        k,mass,grad=radial_kinetic_energy(u,2.,v)
        kt,mt,gt=radial_kinetic_energy(u.swapaxes(-1,-2),2.,v.swapaxes(-1,-2))
        np.testing.assert_array_equal(k,kt)
        np.testing.assert_allclose(mass,mt,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(grad,gt,rtol=1e-12)
        self.assertAlmostEqual(float(mass.sum()),.5*np.mean(u*u+v*v),places=12)
    def test_validation(self):
        for u,l,v in [(np.zeros((2,3)),0,None),(np.zeros((0,3)),1,None),
                      (np.zeros((2,3)),1,np.zeros((3,2))),(np.full((2,3),np.nan),1,None)]:
            with self.assertRaises(ValueError): radial_kinetic_energy(u,l,v)


from isopleth.spectral_energy import spectral_error_components

class SpectralErrorTests(unittest.TestCase):
    def test_translation_preserves_power_but_not_field(self):
        for shape in [(17,), (8,), (5,7), (8,10)]:
            rng = np.random.default_rng(19)
            field = rng.normal(size=shape)
            shifted = np.roll(field, 1, axis=-1)
            r = spectral_error_components(field, shifted)
            self.assertLess(r["amplitude_mse"],1e-28)
            self.assertGreater(r["phase_mse"],0.1)
            self.assertAlmostEqual(r["mse"],np.mean((field-shifted)**2),places=12)
            self.assertAlmostEqual(r["amplitude_mse"] + r["phase_mse"],r["mse"],places=12)

    def test_amplitude_and_mixed_components(self):
        a = np.arange(12.).reshape(3,4)
        r = spectral_error_components(a, 2*a)
        self.assertAlmostEqual(r["phase_mse"],0.,places=25)
        self.assertAlmostEqual(r["amplitude_mse"],np.mean(a*a),places=12)
        rng = np.random.default_rng(77)
        for _ in range(30):
            x,y = rng.normal(size=(2,5,9))
            r = spectral_error_components(x,y)
            self.assertGreaterEqual(min(r.values()),0)
            self.assertAlmostEqual(r["amplitude_mse"] + r["phase_mse"],np.mean((x-y)**2),places=12)

    def test_invalid_inputs(self):
        for a,b in [(np.ones(3), np.ones(4)), ([], []), ([1j], [1j]), ([np.nan],[0]), (np.zeros((2,2,2)),np.zeros((2,2,2)))]:
            with self.assertRaises(ValueError):
                spectral_error_components(a,b)


from isopleth import spectral_energy

class FiniteDomainErrorTests(unittest.TestCase):
    def test_overlap_can_hide_large_boundary_error(self):
        a=np.arange(1,13,dtype=float).reshape(3,4)
        b=np.full_like(a,100); b[1:,1:]=a[:-1,:-1]
        got=spectral_energy.finite_domain_error(a,b,shift=(-1,-1))
        self.assertEqual(got["overlap_count"],6)
        self.assertEqual(got["paired_mse"],0)
        self.assertEqual(got["reference_only_squared_error"],float(np.square(a[2,:]).sum()+np.square(a[:2,3]).sum()))
        self.assertEqual(got["prediction_only_squared_error"],60000)
        self.assertGreater(got["zero_extended_mse"],3000)

    def test_union_grid_oracle_and_no_overlap(self):
        rng=np.random.default_rng(350)
        for shape in [(5,),(4,6)]:
            for _ in range(25):
                a,b=rng.normal(size=(2,*shape))
                shift=tuple(int(rng.integers(-n-1,n+2)) for n in shape)
                aa={i:float(a[i]) for i in np.ndindex(shape)}
                bb={tuple(i+j for i,j in zip(idx,shift)):float(b[idx]) for idx in np.ndindex(shape)}
                both=aa.keys() & bb.keys(); union=aa.keys() | bb.keys()
                expected=sum((aa.get(i,0)-bb.get(i,0))**2 for i in union)/len(union)
                got=spectral_energy.finite_domain_error(a,b,shift=shift)
                self.assertEqual(got["overlap_count"],len(both))
                self.assertEqual(got["union_count"],len(union))
                self.assertAlmostEqual(got["zero_extended_mse"],expected,places=12)
                if not both:self.assertIsNone(got["paired_mse"])
                else:self.assertAlmostEqual(got["paired_mse"],sum((aa[i]-bb[i])**2 for i in both)/len(both))
        with self.assertRaises(ValueError): spectral_energy.finite_domain_error([1],[2],shift=(.5,))
        with self.assertRaises(ValueError): spectral_energy.finite_domain_error([1],[np.nan],shift=(0,))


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
