import unittest
import numpy as np
from irreversible import analyze, torus
from causal_geometry import example, reconstruct
from information_geometry import spectrum


def cycle(n, bias):
    shift = np.roll(np.eye(n), 1, axis=1)
    return (1+bias)*shift + (1-bias)*shift.T


class Tests(unittest.TestCase):
    def test_old_clock_is_reversible(self):
        p, r = example()
        self.assertTrue(reconstruct(p, r).precedes(0, 4))
        self.assertAlmostEqual(analyze(r).production, 0)

    def test_cycle_obstructs_clock(self):
        r = cycle(3, .5)
        with self.assertRaisesRegex(ValueError, "circulation"):
            reconstruct(np.eye(3), r)
        result = analyze(r)
        self.assertAlmostEqual(result.production, np.log(3))
        self.assertAlmostEqual(result.affinity[0, 1]+result.affinity[1, 2]
                               +result.affinity[2, 0], 3*np.log(3))

    def test_reverse_nonuniform(self):
        r = cycle(5, .4)/np.arange(1, 6)[:, None]
        f = analyze(r)
        rev = (f.stationary[:, None]*r).T/f.stationary[:, None]
        g = analyze(rev)
        np.testing.assert_allclose(f.current, -g.current, atol=1e-13)
        np.testing.assert_allclose(f.laplacian, g.laplacian, atol=1e-13)
        self.assertAlmostEqual(f.production, g.production)
        self.assertGreater(f.production, 0)

    def test_fixed_geometry(self):
        p = np.array([.1, .2, .3, .4])
        w = np.ones((4, 4))-np.eye(4)
        k = np.zeros_like(w)
        k[:3, :3] = cycle(3, 1)/2 - cycle(3, 1).T/2
        base = analyze(w/p[:, None])
        for b in (.1, .4, .8):
            f = analyze((w+b*k)/p[:, None])
            np.testing.assert_allclose(f.stationary, p)
            np.testing.assert_allclose(f.laplacian, base.laplacian)
            self.assertAlmostEqual(f.production, 6*b*np.log((1+b)/(1-b)))

    def test_dense_vs_fourier(self):
        for n in (3, 4, 6):
            r = np.kron(cycle(n, .5), np.eye(n))+np.kron(np.eye(n), cycle(n, 0))
            f = analyze(r)
            sigma, levels = torus(n, 2, .5)
            self.assertAlmostEqual(f.production, sigma)
            np.testing.assert_allclose(np.linalg.eigvalsh(f.laplacian),
                                       np.sort(levels), atol=1e-12)

    def test_same_size_production_different_dimensions(self):
        values = []
        for n, d in [(64, 2), (16, 3), (8, 4), (4, 6)]:
            sigma, levels = torus(n, d, .5)
            self.assertEqual(len(levels), 4096)
            self.assertAlmostEqual(sigma, np.log(3))
            values.append(spectrum(levels, 2).dimension)
        self.assertGreater(max(values)-min(values), 2)

    def test_random_chains(self):
        rng = np.random.default_rng(31)
        for n in range(3, 15):
            r = rng.lognormal(size=(n, n))
            np.fill_diagonal(r, 0)
            f = analyze(r)
            self.assertGreater(f.production, 0)
            np.testing.assert_allclose(f.current.sum(1), 0, atol=1e-12)
            np.testing.assert_allclose(f.laplacian @ np.sqrt(f.stationary), 0, atol=1e-12)

    def test_invalid(self):
        for r in (np.zeros((3, 3)), np.eye(2), [[0, 1], [0, 0]], [[0, -1], [1, 0]]):
            with self.assertRaises(ValueError):
                analyze(r)


if __name__ == "__main__":
    unittest.main()
