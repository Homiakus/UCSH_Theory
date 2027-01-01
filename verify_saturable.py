import unittest
import numpy as np
from saturable import stationary, energy, kinetic, response, evolve, shift_fit
from self_trapping import frames


class Saturation(unittest.TestCase):
    def test_energy_gradient(self):
        rng = np.random.default_rng(42)
        z,h = [(.1*rng.normal(size=(6,)*3)+.1j*rng.normal(size=(6,)*3))
               for _ in range(2)]
        for s in (0,100):
            d = (energy(z+1e-6*h,30,s)-energy(z-1e-6*h,30,s))/2e-6
            expected = 2*np.vdot(h,kinetic(z)-response(abs(z)**2,30,s)*z).real
            self.assertAlmostEqual(d,expected,places=7)

    def test_cubic_limit(self):
        z = np.eye(8)[:, :, None]*np.ones(8)/8
        for (_,a),(_,b,_,_) in zip(evolve(z,7,0,.1,1),frames(z,7,.1,1)):
            np.testing.assert_allclose(a,b,atol=1e-12)

    def test_stationarity(self):
        u,mu,err = stationary((24,16,16),30,100)
        self.assertLess(err,1e-9)
        self.assertLess(mu,0)
        self.assertAlmostEqual((u*u).sum(),1)
        self.assertGreater(u.max()**2,.03)
        for t,z in evolve(u,30,100,.1,2):
            self.assertLess(np.linalg.norm(z-u*np.exp(-1j*mu*t)),1e-4)

    def test_transport(self):
        u,_,_ = stationary((24,16,16),30,100)
        z = u*np.exp(1j*np.pi*np.arange(24)[:,None,None]/6)
        for t,v in evolve(z,30,100,.2,24):
            pass
        shift,fit = shift_fit(u,v)
        self.assertEqual(shift,4)
        self.assertGreater(fit,.94)
        self.assertLess(abs(energy(v,30,100)-energy(z,30,100)),1e-5)
        self.assertAlmostEqual((abs(v)**2).sum(),1)

    def test_symmetric_collision(self):
        from collision_fit import lobes
        from saturable import prepare
        u,_,_ = stationary((48,16,16),30,100)
        z = prepare(u,4,np.pi)
        self.assertAlmostEqual((abs(z)**2).sum(),2)
        for t,v in evolve(z,30,100,.4,4):
            pass
        left,right = lobes(v,u)
        self.assertAlmostEqual(left[0],.5)
        self.assertEqual(left[1],-right[1])
        self.assertAlmostEqual(left[2],right[2])

    def test_fit(self):
        z = np.random.default_rng(1).normal(size=(24,8,8))
        j,r = shift_fit(z,-2j*np.roll(z,-5,axis=0))
        self.assertEqual(j,-5)
        self.assertAlmostEqual(r,1)


if __name__ == '__main__':
    unittest.main()
