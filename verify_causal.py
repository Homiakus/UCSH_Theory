import unittest
import numpy as np
from causal_geometry import example, reconstruct
from information_geometry import information_laplacian


def intervals(f):
    x = f.coordinates
    v = x[:, None] - x[None, :]
    return np.einsum("ijk,kl,ijl->ij", v, f.metric, v)


class CausalTests(unittest.TestCase):
    def test_signature_and_order(self):
        f = reconstruct(*example())
        np.testing.assert_allclose(np.linalg.eigvalsh(f.metric), [-1, -1, -1, 1])
        np.testing.assert_allclose(f.metric @ f.metric, np.eye(4), atol=1e-12)
        self.assertEqual([(i, j) for i in range(5) for j in range(5)
                          if f.precedes(i, j)], [(i, 4) for i in range(4)])

    def test_reverse_same_geometry(self):
        p, r = example()
        f, g = reconstruct(p, r), reconstruct(p, r.T)
        np.testing.assert_allclose(intervals(f), intervals(g), atol=1e-12)
        self.assertTrue(g.precedes(4, 0))
        self.assertFalse(g.precedes(0, 4))

    def test_symmetric_kernel_and_permutations(self):
        p, r = example()
        w = -information_laplacian(p, .3)
        np.fill_diagonal(w, 0)
        g = reconstruct(p[::-1, ::-1], (w*r)[::-1, ::-1])
        np.testing.assert_allclose(intervals(g), intervals(reconstruct(p, r))[::-1, ::-1],
                                   atol=1e-12)

    def test_cycle(self):
        p, r = example()
        r[0, 1] = 3
        with self.assertRaisesRegex(ValueError, "circulation"):
            reconstruct(p, r)

    def test_no_bias(self):
        p, r = example()
        with self.assertRaisesRegex(ValueError, "no resolved"):
            reconstruct(p, r+r.T)

    def test_inconsistent_duplicate(self):
        p, r = example()
        p[4] = p[0]
        with self.assertRaisesRegex(ValueError, "not affine"):
            reconstruct(p, r)

    def test_dimension_not_fixed(self):
        for n in (3, 4, 6, 8):
            r = np.ones((n, n))
            r[:, -1] = 3
            f = reconstruct(np.eye(n), r)
            np.testing.assert_allclose(np.linalg.eigvalsh(f.metric), [-1]*(n-2)+[1])

    def test_rotated_clifford_symbol(self):
        f = reconstruct(*example())
        x = np.array([[0, 1], [1, 0]])
        y = np.array([[0, -1j], [1j, 0]])
        z = np.diag([1, -1])
        gamma = np.array([np.kron(z, np.eye(2))] +
                         [np.kron(x, a) for a in (x, y, z)])
        def cliff(v):
            return np.einsum("i,ijk->jk", v, gamma)
        eta = cliff(f.axis)
        for w in f.coordinates - f.coordinates[0]:
            t = w @ f.axis
            D = t*eta + 1j*cliff(w-t*f.axis)
            adj = D.conj().T
            np.testing.assert_allclose(eta@D@eta, adj, atol=1e-12)
            np.testing.assert_allclose(D@D, (w@f.metric@w)*np.eye(4), atol=1e-12)
            np.testing.assert_allclose((D@adj+adj@D)/2, (w@w)*np.eye(4), atol=1e-12)

    def test_missing_rate(self):
        p, r = example()
        r[1, 0] = 0
        with self.assertRaises(ValueError):
            reconstruct(p, r)


if __name__ == "__main__":
    unittest.main()
