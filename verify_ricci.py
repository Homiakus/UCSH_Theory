import unittest
import numpy as np
from scipy.optimize import linprog
from scipy.sparse.csgraph import shortest_path
from ricci_geometry import Geometry, regular, surface_fraction


class RicciTests(unittest.TestCase):
    def test_complete(self):
        for n in (3, 5, 9):
            g = Geometry(~np.eye(n, dtype=bool))
            d, w = g.transport(np.ones(len(g.i)))
            np.testing.assert_allclose(1-w/d, n/(2*(n-1)))

    def test_flat_cycle(self):
        b = np.roll(np.eye(12, dtype=bool), 1, axis=1)
        g = Geometry(b | b.T)
        d, w = g.transport(np.ones(12))
        np.testing.assert_allclose(d, w)

    def test_transport_lp(self):
        rng = np.random.default_rng(42)
        g = Geometry(regular(12, 3, rng))
        x = rng.uniform(.2, 2, len(g.i))
        _, w = g.transport(x)
        distances = shortest_path(g.matrix(x))
        for t in (0, 3, 7):
            i, j = g.i[t], g.j[t]
            u, p = np.unique(g.atoms[i], return_counts=True)
            v, q = np.unique(g.atoms[j], return_counts=True)
            m = len(u)
            constraints = np.vstack([np.kron(np.eye(m), np.ones((1,m))),
                                     np.tile(np.eye(m), (1,m))])
            res = linprog(distances[np.ix_(u,v)].ravel(), A_eq=constraints,
                          b_eq=np.r_[p,q]/p.sum(), method='highs')
            self.assertTrue(res.success)
            self.assertAlmostEqual(w[t], res.fun)

    def test_scale_and_geodesic(self):
        rng = np.random.default_rng(31)
        g = Geometry(regular(24, 6, rng))
        x = rng.uniform(.1, 2, len(g.i))
        y = g.update(x)
        self.assertAlmostEqual(y.mean(), 1)
        np.testing.assert_allclose(y, g.update(3*x))
        np.testing.assert_allclose(y, g.transport(y)[0])

    def test_triangulated_torus(self):
        nodes = np.arange(49).reshape(7, 7)
        b = np.zeros((49, 49), bool)
        for offset in ((1,0), (0,1), (1,1)):
            b[nodes, np.roll(nodes, offset, axis=(0,1))] = True
        g = Geometry(b | b.T)
        x = np.ones(len(g.i))
        np.testing.assert_allclose(g.update(x), x)
        self.assertEqual(g.measure(x)[-2:], [1., 1.])
        self.assertEqual(surface_fraction(~np.eye(7, dtype=bool), .5), 0)

    def test_reject(self):
        for b in (np.zeros((5,5)), np.eye(3), [[0,1,1],[1,0,0],[1,0,0]]):
            with self.assertRaises(ValueError):
                Geometry(b)


if __name__ == '__main__':
    unittest.main()
