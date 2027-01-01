import unittest
import numpy as np
from vortex import array, angular, simulate, winding
from moving_sound import branch, velocities, measure
from saturable import kinetic, response
from acoustic import RHO


class Flow(unittest.TestCase):
    def test_derivative(self):
        for k in (.03,.4,1.):
            a,b = [np.array(branch(.5,k+h)) for h in (1e-6,-1e-6)]
            d,c = (a-b)/2e-6
            np.testing.assert_allclose(velocities(.5,k),[d-c,d+c],atol=1e-8)

    def test_flow_reversal(self):
        a,b = [measure(j,4,duration=20) for j in (16,-16)]
        self.assertAlmostEqual(a[8],b[8])
        self.assertAlmostEqual(a[9],-b[9])
        self.assertLess(a[-1],1e-6)
        self.assertLess(a[7],0)
        self.assertGreater(velocities(np.pi/6,1.)[1],0)

    def test_vortex(self):
        u,err = array(32)
        self.assertLess(err,1e-11)
        w = winding(u)
        self.assertEqual(abs(w).sum(),4)
        self.assertEqual(w.sum(),0)
        np.testing.assert_array_equal(winding(u.conj()),-w)
        self.assertAlmostEqual(angular(u,5),-angular(u.conj(),5))
        z = u[:,:,None]*(-1.)**np.indices((32,32,4)).sum(axis=0)
        residual = kinetic(z)-(response(abs(z)**2,30,100)+2-response(RHO,30,100))*z
        self.assertLess(abs(residual).max(),1e-11)

    def test_unforced(self):
        u,_ = array(32)
        for noise in (0,.02):
            row = list(simulate(u,4,0,.2,48,noise))[-1]
            self.assertEqual(row[6:8],(4,4))
            self.assertGreater(row[9],.999)
            self.assertLess(abs(row[10]),1e-5)
            self.assertLess(abs(row[11]),1e-9)


if __name__ == '__main__':
    unittest.main()
