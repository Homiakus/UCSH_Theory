import unittest
import numpy as np
from skyrme import initial, functional, project, relax, unit, degree
from skyrme_gauge import smooth
from skyrme_motion import kick, motion
from skyrme_pair import pair


class Skyrme(unittest.TestCase):
    def test_derivative(self):
        z = initial(16,7,1)
        rng = np.random.default_rng(42)
        v = rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)
        for log in (True,False):
            stats,g = functional(z,h=.75,log=log)
            self.assertLess(abs((z.conj()*g).sum(0)).max(),1e-10)
            def energy(t):
                return sum(functional(unit(z+t*v),h=.75,grad=False,log=log)[:2])
            self.assertAlmostEqual((energy(1e-6)-energy(-1e-6))/2e-6,
                                   np.vdot(g,v).real,delta=2e-5)

    def test_local_phase(self):
        z = initial(24,11,1)
        v = z*np.exp(1j*np.random.default_rng(42).uniform(-np.pi,np.pi,z.shape[1:]))
        np.testing.assert_allclose(functional(z,grad=False),functional(v,grad=False))
        w,err = smooth(v)
        self.assertLess(err,1e-10)
        self.assertEqual(degree(w),1)
        self.assertAlmostEqual(abs(np.vdot(smooth(z)[0],w))/w[0].size,1.)

    def test_relaxation(self):
        z = initial(20,9,1)
        w,_ = relax(z,steps=15)
        self.assertLess(sum(functional(w)[0][:2]),sum(functional(z)[0][:2]))
        self.assertEqual(degree(w),1)

    def test_pair(self):
        for phi in (0,np.pi):
            self.assertEqual(degree(pair(phi)),2)

    def test_wave_reversal(self):
        z = initial(16,7,1)
        v = kick(z,.1,17)
        _,a,b,_ = list(motion(z,v,.05,.5))[-1]
        np.testing.assert_allclose((abs(a)**2).sum(0),1,atol=1e-12)
        _,c,d,_ = list(motion(a,-b,.05,.5))[-1]
        np.testing.assert_allclose(c,z,atol=1e-11)
        np.testing.assert_allclose(d,-v,atol=1e-11)

    def test_scale_competition(self):
        values = [functional(initial(24,r,1),grad=False) for r in (6,8,11)]
        self.assertTrue(values[0][0]<values[1][0]<values[2][0])
        self.assertTrue(values[0][1]>values[1][1]>values[2][1])
        self.assertLess(sum(values[1][:2]),min(sum(a[:2]) for a in values[::2]))


if __name__ == '__main__':
    unittest.main()
