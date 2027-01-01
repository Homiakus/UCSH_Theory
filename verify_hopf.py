import unittest
import numpy as np
from hopf import degree, texture, spin, excess, helicity, evolve_pair, unit
from saturable import evolve


class Hopf(unittest.TestCase):
    def test_degree(self):
        for m in (-2,-1,0,1,2):
            u = texture(24,11,m)
            self.assertEqual(degree(u),m)
            self.assertEqual(degree(u,1),m)
            self.assertEqual(degree(u[:,::-1]),-m)

    def test_gauge_and_normalization(self):
        u = texture(24,11,1)
        x = np.indices(u.shape[1:])[0]
        v = u*np.exp(.3j*np.cos(2*np.pi*x/24))
        self.assertEqual(degree(v),1)
        np.testing.assert_allclose(spin(v),spin(u),atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(spin(v),axis=-1),1)
        u[:,0,0,0] = 0
        with self.assertRaises(ValueError):
            unit(u)

    def test_spin_only(self):
        coarse = helicity(texture(16,7,1))
        fine = helicity(texture(32,15,1))
        self.assertLess(abs(fine-1),abs(coarse-1))
        self.assertAlmostEqual(fine,1,delta=.02)

    def test_symmetry(self):
        u = texture(16,7,1)
        rot = np.array([[1,1j],[1j,1]])/np.sqrt(2)
        rotate = lambda z:np.einsum('ij,jxyz->ixyz',rot,z)
        self.assertAlmostEqual(excess(u),excess(rotate(u)))
        for (_,v),(_,w) in zip(evolve_pair(u,.2,2),evolve_pair(rotate(u),.2,2)):
            np.testing.assert_allclose(w,rotate(v),atol=1e-13)
        self.assertLess(abs(excess(v)-excess(u)),1e-6)

    def test_interpolated_zero(self):
        from hopf_event import scan
        events = list(scan(.5))
        self.assertEqual(len(events),1)
        _,t,x,y,z,w,res = events[0]
        self.assertTrue(65<t<66 and w>0)
        self.assertLess(res,1e-12)

    def test_one_component(self):
        u = texture(12,5,1)
        u[1] = 0
        carrier = (-1.)**np.indices(u.shape[1:]).sum(axis=0)
        for (t,v),(_,w) in zip(evolve_pair(u,.1,1),evolve(carrier*u[0],30,100,.1,1)):
            np.testing.assert_allclose(carrier*v[0]*np.exp(-2j*t),w,atol=1e-13)


if __name__ == '__main__':
    unittest.main()
