import math
import unittest
import numpy as np
from scipy.special import jv
from lattice_modes import green, modes, critical, depth, bound_mass


class ModeTests(unittest.TestCase):
    def test_line(self):
        for x in (.01,.1,.5):
            g = math.sqrt(x*(x+2))
            self.assertAlmostEqual(depth(1,x),g,places=10)
            self.assertAlmostEqual(bound_mass(1,x),g/(1+x),places=10)
            for r in (0,1,6):
                self.assertAlmostEqual(green(1,x,r),(1+x-g)**r/g,places=10)

    def test_independent_fourier_quadrature(self):
        for d in (1,2,3):
            p = 2*np.pi*np.arange(64)/64
            e = np.zeros(1)
            for _ in range(d):
                e = np.add.outer(e,(1-np.cos(p))/d).ravel()
            for r in (0,3):
                value = np.mean(np.tile(np.cos(r*p),64**(d-1))/(e+.5))
                self.assertAlmostEqual(value,green(d,.5,r),places=10)

    def test_threshold(self):
        for d in range(1,7):
            self.assertEqual(critical(d)==0,d<=2)
            self.assertEqual(math.isfinite(green(d,0.,0,1)),d>4)
            self.assertAlmostEqual(depth(d,.3*d,d),d*depth(d,.3))

    def test_finite_box(self):
        ring = np.roll(np.eye(96),1,axis=1)
        op = np.eye(96)-(ring+ring.T)/2
        for count in (2,4):
            sites = np.arange(count)*4
            h = op.copy()
            h[sites,sites] -= 1.5
            values = np.linalg.eigvalsh(h)
            np.testing.assert_allclose(-values[:count][::-1],modes(1,count,4),atol=1e-11,rtol=0)

    def test_four_site_gap(self):
        for d in (1,3,6):
            e = modes(d,4,2)
            self.assertGreaterEqual(e.min(),.5)
            self.assertLessEqual(e.max(),1.5)
            self.assertTrue(np.all(np.diff(e)>0))

    def test_second_moment(self):
        for d in range(1,7):
            for scale in (1,d):
                k = np.arange(-80,81)
                t = 5.
                r2 = d*np.sum((k*jv(k,scale*t/d))**2)
                self.assertAlmostEqual(r2,(scale*t)**2/(2*d))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            modes(2,2,1)
        with self.assertRaises(ValueError):
            depth(3,0)


if __name__ == '__main__':
    unittest.main()
