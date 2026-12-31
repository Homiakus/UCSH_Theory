import unittest
import numpy as np
from quantum_geometry import (torus, pair_state, entropy, diagnostics,
                              correlations, strongest, geometry)


def amplitudes(b, theta):
    n = len(b)
    bits = (np.arange(2**n)[:, None] >> np.arange(n-1, -1, -1)) & 1
    phase = np.sum((bits @ np.triu(b, 1))*bits, axis=1)
    return (np.exp(1j*theta*phase)/np.sqrt(2**n)).reshape([2]*n)


class QuantumTests(unittest.TestCase):
    def test_partial_trace_and_all_outcomes(self):
        rng = np.random.default_rng(42)
        graph = np.triu(rng.random((7, 7)) < .45, 1)
        graph |= graph.T.copy()
        for theta in (.73, np.pi):
            psi = amplitudes(graph, theta)
            data = correlations(graph, theta)
            for i, j in zip(*np.triu_indices(7, 1)):
                mat = np.moveaxis(psi, (i,j), (0,1)).reshape(4,-1)
                rho = mat @ mat.conj().T
                shared = int((graph[i]&graph[j]).sum())
                link = int(graph[i,j])
                a,b = graph[[i,j]].sum(1)-shared-link
                np.testing.assert_allclose(pair_state(a,b,shared,link,theta), rho, atol=1e-12)
                np.testing.assert_allclose(data[:5,i,j], diagnostics(rho), atol=1e-12)
                for post in mat.T:
                    post = post/np.linalg.norm(post)
                    self.assertAlmostEqual(diagnostics(np.outer(post, post.conj()))[1],
                                           data[5,i,j])

    def test_product_and_bell(self):
        self.assertAlmostEqual(entropy(np.eye(4)/4), 2)
        for t, target in [(0,0), (np.pi,.5)]:
            self.assertAlmostEqual(diagnostics(pair_state(0,0,0,1,t))[1], target)

    def test_hidden_edges(self):
        for d, n in [(1,8),(2,5),(3,4),(4,4)]:
            g = torus(n,d)
            data = correlations(g, np.pi)
            self.assertFalse(strongest(data[0]).any())
            np.testing.assert_array_equal(strongest(data[5]), g)
            np.testing.assert_allclose(data[2][~np.eye(len(g),dtype=bool)], 2, atol=1e-12)

    def test_arbitrary_graph(self):
        rng = np.random.default_rng(99)
        g = np.triu(rng.random((28,28)) < .25, 1)
        g |= g.T.copy()
        for t in (0.3,1.9,np.pi):
            scores = correlations(g,t)
            np.testing.assert_allclose(scores[5], g*abs(np.sin(t/2))/2, atol=1e-12)
            np.testing.assert_array_equal(strongest(scores[5]), g)
            self.assertFalse(strongest(scores[4]).any())

    def test_disconnected(self):
        self.assertEqual(geometry(np.zeros((5,5),bool)), ['NA']*4)


if __name__ == '__main__':
    unittest.main()
