import unittest
import numpy as np
from pair_force import stationary, pair, scan, accel, trace, energy
from pair_stationary import solve, diagnose
from pair_range import compare


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u,_,_ = stationary((64,16,16),30,100)

    def test_normalization_and_conjugation(self):
        for r in (7,8):
            z = pair(self.u,r,.7)
            self.assertAlmostEqual((abs(z)**2).sum(),2)
            np.testing.assert_allclose(z.conj(),pair(self.u,r,-.7))

    def test_energy_and_acceleration(self):
        for phi,sign in [(0,-1),(np.pi,1)]:
            row = list(scan(self.u,phi))[6]
            self.assertEqual(row[3],8)
            self.assertGreater(sign*row[5],0)
            self.assertGreater(sign*row[6],0)
            last = list(trace(self.u,8,phi,.125,1))[-1]
            self.assertAlmostEqual(last[5],row[6],delta=4e-6)
            self.assertLess(abs(last[9]),1e-7)

    def test_stationary_curvature(self):
        w,mu,err = solve(self.u,18,0)
        self.assertLess(err,1e-9)
        self.assertGreater(w.min(),0)
        v = np.sign(np.arange(len(w))-len(w)//2)[:,None,None]*w
        v -= w*(w*v).sum()/2
        v /= np.linalg.norm(v)
        def e(h):
            z = w+h*v
            return energy(z*np.sqrt(2/(z*z).sum()),30,100)
        h = 1e-3
        curvature = (e(h)+e(-h)-2*e(0))/(2*h*h)
        self.assertLess(curvature,-.1)
        self.assertAlmostEqual(curvature,diagnose(self.u,18,0)[-1],delta=1e-6)

    def test_range_models(self):
        rows = np.loadtxt('docs/pair_force.csv',delimiter=',',skiprows=1)
        for _,_,_,k,short,long in compare(rows):
            self.assertTrue(.57<k<.61)
            self.assertLess(short,.02)
            self.assertGreater(long,1)


if __name__ == '__main__':
    unittest.main()
