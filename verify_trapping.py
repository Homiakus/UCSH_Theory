import unittest
import numpy as np
from self_trapping import evolve, run


class Trapping(unittest.TestCase):
    def test_uniform(self):
        for d in (1, 2, 3):
            self.assertAlmostEqual(run(4,d,-2,8,.02,3)[7], 4**(-d))

    def test_pinning_and_convergence(self):
        for d in (1, 2, 3):
            coarse, fine = [run(4,d,-1,8,h,4) for h in (.04,.02)]
            self.assertGreater(fine[9], .75)
            self.assertLess(fine[10], 1e-11)
            self.assertLess(fine[11], .3*coarse[11])
            self.assertLess(run(4,d,-1,0,.02,4)[9], .75)

    def test_linearized_growth(self):
        for n,d in [(64,1),(8,2),(4,3)]:
            e = (1-np.cos(2*np.pi/n))/d
            rate = np.sqrt(complex(e*(.25-e)))
            wave = np.cos(2*np.pi*np.indices((n,)*d)[0]/n)
            z = 1+1e-6*wave
            z /= np.linalg.norm(z)
            row = list(evolve(z,8,.01,8))[-1]
            self.assertAlmostEqual((64*row[5]-1)/2e-6, np.cosh(8*rate).real, delta=.0001)


if __name__ == '__main__':
    unittest.main()
