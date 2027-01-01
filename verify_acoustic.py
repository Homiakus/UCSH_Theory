import unittest
import numpy as np
from acoustic import RHO, clocks, speed, frequency, ray, flow, dark, axial_k
from saturable import response
from wall_scattering import crossing


class Acoustic(unittest.TestCase):
    def test_long_wave(self):
        for rho in [RHO/2,RHO,.01,.02]:
            self.assertAlmostEqual(frequency(rho,.0001)/.0001,speed(rho),delta=1e-7)
        self.assertGreater(speed(.01),speed(.02))
        self.assertGreater(abs(clocks(RHO/2)[-1]-clocks(RHO/2)[-3]),.1)

    def test_hamiltonian(self):
        z = np.array([-.7,.9,.13,-.04])
        for lattice in (True,False):
            def h(x):
                return flow(x,.5,lattice)[0]
            grad = np.array([(h(z+d)-h(z-d))/2e-6 for d in 1e-6*np.eye(4)])
            np.testing.assert_allclose(flow(z,.5,lattice)[1],
                                       np.r_[grad[2:],-grad[:2]],atol=1e-8)

    def test_symmetry(self):
        self.assertAlmostEqual(ray(0,1,.25,True)[4],0)
        a,b = [ray(-.5,y,.25,True) for y in (1,-1)]
        self.assertLess(a[4],0)
        self.assertAlmostEqual(a[4],-b[4])
        self.assertLess(a[-1],1e-8)
        self.assertGreater(ray(.5,1,.25,True)[4],0)

    def test_stationary_wall(self):
        u = dark(256)
        r = axial_k(u)+(response(u*u,30,100)-response(RHO,30,100))*u
        self.assertLess(abs(r).max(),1e-12)
        self.assertEqual(u[128],0)
        self.assertAlmostEqual(u[64]**2,RHO)

    def test_transmission(self):
        row = crossing(dark(512),.4)
        self.assertGreater(row[-2],.99)
        self.assertLess(abs(row[-1]),1e-9)
        self.assertLess(row[-4],.01)


if __name__ == '__main__':
    unittest.main()
