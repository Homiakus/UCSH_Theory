import unittest
import numpy as np
from scale_geometry import compress, probe, common_window, hierarchy
from adaptive_geometry import lap, dimensions
from ricci_geometry import regular


def torus(side, axes):
    grid = np.arange(side**axes).reshape((side,)*axes)
    w = np.zeros((grid.size, grid.size))
    for axis in range(axes):
        w[grid, np.roll(grid, 1, axis=axis)] = 1.
    return w+w.T


class ScaleTests(unittest.TestCase):
    def test_energy_and_associativity(self):
        w = regular(32, 3, np.random.default_rng(42)).astype(float)
        mass = np.arange(1,33)
        labels = np.arange(32)//2
        a, m = compress(w, mass, labels)
        v = np.sin(np.arange(16))
        self.assertAlmostEqual(v@lap(a)@v, v[labels]@lap(w)@v[labels])
        self.assertAlmostEqual(m@(v*v), mass@(v[labels]**2))
        twice = compress(a, m, np.arange(16)//2)
        direct = compress(w, mass, labels//2)
        for x, y in zip(twice, direct):
            np.testing.assert_array_equal(x, y)

    def test_exact_torus_compression(self):
        for axes in (1, 2, 3):
            w = torus(8, axes)
            ids = np.indices((8,)*axes).reshape(axes,-1)//2
            labels = np.ravel_multi_index(tuple(ids), (4,)*axes)
            a, m = compress(w, np.ones(len(w)), labels)
            np.testing.assert_array_equal(a, 2**(axes-1)*torus(4, axes))
            np.testing.assert_array_equal(m, np.full(len(a), 2**axes))
            d, scale, _ = probe(a, m)
            self.assertAlmostEqual(scale, axes)
            ev = 1-np.cos(2*np.pi*np.arange(4)/4)
            np.testing.assert_allclose(d, axes*dimensions(ev/axes), atol=1e-10)

    def test_history(self):
        w = torus(8, 2)
        for (a, m), (other, p) in hierarchy(w, 7):
            self.assertEqual(len(a), len(other))
            for x, mu in ((a,m), (other,p)):
                self.assertEqual(mu.sum(), len(w))
                self.assertTrue(np.all(x == x.T))
                self.assertGreater(probe(x,mu)[2], 0)

    def test_common_scale_required(self):
        a = np.r_[np.full(17, 3.), np.zeros(17)]
        self.assertEqual(common_window([a])[0], 2.)
        self.assertEqual(common_window([a,a[::-1]])[0], 0.)
        self.assertEqual(common_window([a,2*a])[0], 0.)

    def test_reject_label_gap(self):
        with self.assertRaises(ValueError):
            compress(torus(6,1), np.ones(6), [0,0,0,2,2,2])


if __name__ == '__main__':
    unittest.main()
