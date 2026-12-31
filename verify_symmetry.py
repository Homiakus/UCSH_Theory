import math
import random
import unittest
import numpy as np
from quantum_symmetry import basis, state, mix, cycle_counts, component_sizes, cycle_probe


class SymmetryTests(unittest.TestCase):
    def test_ground_and_defects(self):
        for n in (4,6):
            for target in (1,2,3):
                bits, e = basis(n,target)
                ground = np.flatnonzero(e==0)
                self.assertGreater(len(ground),0)
                self.assertEqual(np.min(e[e>0]),2)
                for k in range(bits.shape[1]):
                    self.assertTrue(np.all(e[ground ^ (1<<k)]==2))
                np.testing.assert_allclose(bits[ground].mean(0), target/(n-1))

    def test_enumeration(self):
        counts = cycle_counts(12)
        for n in range(3,7):
            _, e = basis(n,2)
            self.assertEqual(counts[n], int(np.sum(e==0)))
        self.assertEqual(counts[6],70)
        for n in range(3,13):
            for j in range(10):
                parts = component_sizes(n,counts,random.Random(j))
                self.assertEqual(sum(parts), n)
                self.assertGreaterEqual(min(parts),3)

    def test_full_unitary(self):
        bits,e = basis(4,2)
        psi = state(bits,e,.1)
        rot = np.cos(.23)*np.eye(2)-1j*np.sin(.23)*np.array([[0,1],[1,0]])
        full = np.ones((1,1))
        for _ in range(bits.shape[1]):
            full = np.kron(full,rot)
        np.testing.assert_allclose(mix(psi,e),full@(psi*np.exp(-.37j*e)),atol=1e-12)

    def test_symmetry_and_bound(self):
        bits,e = basis(5,2)
        for pulse in (0.,.001,.1):
            psi = state(bits,e,pulse)
            for _ in range(32):
                self.assertAlmostEqual(np.linalg.norm(psi),1)
                self.assertLessEqual(np.ptp(abs(psi)**2 @ bits),
                                     2*abs(np.sin(pulse/2))+1e-12)
                psi = mix(psi,e)

    def test_filter_is_not_unitary(self):
        bits,e = basis(4,2)
        prob = abs(state(bits,e))**2
        np.testing.assert_allclose(abs(state(bits,e,time=3.))**2,prob)
        self.assertGreater((abs(state(bits,e,cooling=3.))**2)[e==0].sum(),.999)

    def test_disconnected_plateau(self):
        width, four = cycle_probe([128,128])
        self.assertGreaterEqual(width,2)
        self.assertEqual(four,0)
        self.assertEqual(cycle_probe([128]),(width,four))


if __name__ == '__main__':
    unittest.main()
