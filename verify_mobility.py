import unittest
import numpy as np
from mobility import boost, energy, gaussian, link, trial
from self_trapping import evolve


class Mobility(unittest.TestCase):
    def test_complex_response(self):
        rng = np.random.default_rng(42)
        z = rng.normal(size=(8,)*3)+1j*rng.normal(size=(8,)*3)
        z /= np.linalg.norm(z)
        for j in range(-4,5):
            q = 2*np.pi*j/8
            v = boost(z,j)
            self.assertAlmostEqual(energy(v,128),next(evolve(v,128,.02,0))[2])
            self.assertAlmostEqual(energy(v,128)-energy(z,128),
                                   (link(z)*(1-np.exp(1j*q))).real)
            self.assertAlmostEqual(link(v).imag,(link(z)*np.exp(1j*q)).imag)

    def test_flat_and_local(self):
        z = np.ones((4,)*3)/8
        self.assertAlmostEqual(1/link(z),3)
        z.fill(0)
        z.flat[0] = 1
        self.assertEqual(link(z),0)

    def test_parity(self):
        z = gaussian(12)
        a,b = [trial(z,20,j,.1,2) for j in (-1,1)]
        self.assertAlmostEqual(a[8],-b[8])
        self.assertAlmostEqual(a[10],b[10])
        self.assertLess(a[-1],1e-12)

    def test_matched_relativistic_curve(self):
        a = link(gaussian()).real
        q = np.pi/3
        kinetic = a*(1-np.cos(q))
        matched = 3*a*(np.sqrt(1+q*q/3)-1)
        self.assertGreater(matched,kinetic)


if __name__ == '__main__':
    unittest.main()
