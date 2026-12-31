import unittest
import numpy as np
from spectral_selection import action, spectrum, trial
from adaptive_geometry import dimensions


class SelectionTests(unittest.TestCase):
    def test_derivative(self):
        ev = np.array([0., .08, .5, 1.2, 1.8])
        s = 2.**np.arange(-2, 6, .25)
        def log_d(t):
            u = np.outer(t,ev)
            p = np.exp(-u)
            return np.log(2*(p*u).sum(1)/p.sum(1))
        eps = 1e-5
        diff = (log_d(s*np.exp(eps))-log_d(s*np.exp(-eps)))/(2*eps)
        self.assertAlmostEqual(action(ev,s),np.mean(diff**2),places=8)

    def test_ucsh_filters(self):
        ev = np.array([0., .3, 1., 1.4])
        for s in (.1, 1., 8.):
            u = s*ev
            p = np.exp(-u)
            p /= p.sum()
            f = p@( (1-u/2) )
            g = p@(u*(3-u)/2)
            self.assertAlmostEqual(action(ev,[s]),(g/(1-f)-2*f)**2)

    def test_cartesian_power(self):
        base = 1-np.cos(2*np.pi*np.arange(6)/6)
        levels = np.zeros(1)
        scales = np.array([.5, 1., 2., 8.])
        for k in range(1,5):
            levels = np.add.outer(levels,base).ravel()
            np.testing.assert_allclose(dimensions(levels),k*dimensions(base),atol=1e-10)
            self.assertAlmostEqual(action(levels,scales),action(base,scales))
            self.assertAlmostEqual(action(levels/k,k*scales),action(base,scales))

    def test_zero_mode_and_extremes(self):
        self.assertAlmostEqual(action([0,1],[1e-12]),1.)
        self.assertAlmostEqual(action([0,1],[1000]),999**2)
        with self.assertRaises(ValueError):
            action([0,0],[1])
        with self.assertRaises(ValueError):
            spectrum(np.zeros((3,3)))

    def test_duplicate_and_vertex_order(self):
        b = np.roll(np.eye(7),1,axis=1)
        ev = spectrum(b+b.T)
        self.assertAlmostEqual(action(ev,[1,2]),action(np.tile(ev,3),[1,2]))
        np.testing.assert_allclose(ev,spectrum((b+b.T)[::-1,::-1]),atol=1e-12)

    def test_unpenalized_control(self):
        a,b = [trial((32,2,l,0,6)) for l in (1,4)]
        for (row,d),(_,e) in zip(a,b):
            self.assertEqual(row[4],row[5])
            np.testing.assert_array_equal(d,e)


if __name__ == '__main__':
    unittest.main()
