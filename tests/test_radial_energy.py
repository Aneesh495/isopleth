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
