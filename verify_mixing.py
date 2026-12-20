import unittest
import numpy as np
from mixing import C, J, M, currents, response


class MixingTests(unittest.TestCase):
    def test_stability_and_rank(self):
        self.assertGreater(np.linalg.eigvalsh(M-C@C.T).min(), 0)
        self.assertEqual(np.linalg.matrix_rank(C), 2)
        with self.assertRaises(ValueError):
            response(1.)

    def test_gap_poles(self):
        # Exact sign of det(100*k*R^{-1}) multiplied by 100^6,
        # with k=n/100, z=1-k^2.
        def determinant(n):
            a = 100*n*(10000+n*n)-40*100**3
            b = 100*n*(20000+n*n)-50*100**3
            c = 30*n*10000-20*100**3
            return a*b-c*c
        self.assertEqual([int(np.sign(determinant(n))) for n in (19,20,37,38)],
                         [1,-1,-1,1])

    def test_optical_identity(self):
        for u in (1.0001, 1.44, 2., 3., 4., 10.):
            t, v = response(u)
            cut = (t-t.conj().T)/1j
            np.testing.assert_allclose(cut, v.conj().T@v, atol=1e-12, rtol=0)
            self.assertEqual(np.linalg.matrix_rank(cut, tol=1e-10), 2)
            self.assertLess(abs(np.linalg.eigvalsh(cut)[0]), 1e-12)

    def test_single_species(self):
        t, v = response(1.44, C[:, :1])
        self.assertEqual(np.linalg.matrix_rank((t-t.conj().T)/1j, tol=1e-10), 1)
        self.assertEqual(v.shape, (1, 4))

    def test_missing_mixing(self):
        t, _ = response(2.)
        _, wrong = response(2., np.diag(np.diag(C)))
        self.assertGreater(np.linalg.norm((t-t.conj().T)/1j-wrong.conj().T@wrong), .1)

    def test_direct_discretization(self):
        # Solve both discrete and continuum equations before elimination.
        z = 1.44+.3j
        nodes, weights = np.polynomial.legendre.leggauss(96)
        theta = (nodes+1)*np.pi/4
        t = 1/np.cos(theta)**2
        g = np.kron(C, np.sqrt(weights*t/2))
        block = np.block([[M-z*np.eye(2), -g],
                          [-g.T, np.diag(np.tile(t, 2)-z)]])
        rhs = np.vstack([J, np.zeros((2*len(t), 4))])
        actual = np.linalg.solve(block, rhs)[:2]
        expected = np.linalg.solve(M-z*np.eye(2)-C@C.T/np.sqrt(1-z), J)
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)

    def test_transverse_sources(self):
        p, q = np.array([1.,0,0,1]), np.array([1.,0,0,-1])
        x, y = np.eye(4)[1:3]
        for i, a in enumerate((x, y)):
            for j, b in enumerate((x, y)):
                np.testing.assert_allclose(currents(p,q,a,b), J[:,2*i+j])
                np.testing.assert_allclose(currents(p,q,a+2*p,b-3*q), J[:,2*i+j])
                np.testing.assert_allclose(currents(p,q,p,b), 0, atol=1e-14)
                np.testing.assert_allclose(currents(p,q,a,q), 0, atol=1e-14)


if __name__ == '__main__':
    unittest.main(verbosity=2)
