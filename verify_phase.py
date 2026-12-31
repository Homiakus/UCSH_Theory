import itertools
import math
import unittest
import numpy as np
from phase_geometry import exact, lap, measure, sweep


class PhaseTests(unittest.TestCase):
    def test_partition_by_enumeration(self):
        for n in (3, 4, 5):
            i, j = np.triu_indices(n, 1)
            totals = [0]*(len(i)+1)
            for bits in itertools.product((0, 1), repeat=len(i)):
                b = np.zeros((n, n))
                b[i, j] = bits
                totals[sum(bits)] += round(np.linalg.det(lap(b+b.T)[:-1, :-1]))
            for m, value in enumerate(totals):
                expected = 0 if m<n-1 else n**(n-2)*math.comb(len(i)-n+1,m-n+1)
                self.assertEqual(value, expected)

    def test_exact_moments(self):
        n, c = 16, 2.
        rng = np.random.default_rng(42)
        counts = [exact(n, c, rng).sum()/2 for _ in range(1500)]
        p = c/(n+c)
        mu = (n-1)*(n-2)/2*p
        self.assertAlmostEqual(np.mean(counts), n-1+mu, delta=.35)
        self.assertAlmostEqual(np.var(counts), mu*(1-p), delta=1.5)

    def test_toggle_ratios(self):
        b = exact(12, 1, np.random.default_rng(2)).astype(float)
        l = lap(b)[:-1, :-1]
        inv = np.pad(np.linalg.inv(l), ((0,1),(0,1)))
        for i, j in itertools.combinations(range(len(b)), 2):
            x = b.copy()
            sign = 1-2*b[i, j]
            x[i, j] = x[j, i] = 1-b[i, j]
            r = inv[i,i]+inv[j,j]-2*inv[i,j]
            self.assertAlmostEqual(np.linalg.det(lap(x)[:-1, :-1])/np.linalg.det(l),
                                   1+sign*r)

    def test_chain_and_bridge(self):
        rng = np.random.default_rng(19)
        b = ~np.eye(16, dtype=bool)
        for beta in (0, 1, 3):
            b = sweep(b, 1, beta, rng)
            np.testing.assert_array_equal(b,b.T)
            self.assertFalse(b.diagonal().any())
            self.assertGreater(measure(b)[2], 0)
        edge = ~np.eye(2, dtype=bool)
        np.testing.assert_array_equal(sweep(edge, .01, 0, rng), edge)

    def test_heat_bath_mean(self):
        rng = np.random.default_rng(151)
        b = exact(8, 2, rng)
        samples = []
        for _ in range(500):
            b = sweep(b, 2, 1, rng)
            samples.append(b.sum()/2)
        self.assertAlmostEqual(np.mean(samples), 7+21*.2, delta=.5)


if __name__ == '__main__':
    unittest.main()
