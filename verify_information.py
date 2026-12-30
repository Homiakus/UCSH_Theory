"""Run with python verify_information.py."""
import unittest
import numpy as np
import sympy as sp
from information_geometry import information_laplacian, spectrum


class InformationTests(unittest.TestCase):
    def test_exact_flow_and_filters(self):
        s = sp.Symbol("s", positive=True)
        h = sp.Function("H")(s)
        d = -2*s*h.diff(s)/h
        fisher = s**2 * sp.diff(sp.log(h), s, 2)
        flow = s*d.diff(s)
        for expr in [flow-d+2*fisher,
                     (h+s*h.diff(s)/2)/h-1+d/4,
                     -(3*s*h.diff(s)+s**2*h.diff(s, 2))/(2*h)
                     -d*(4-d)/8-flow/4]:
            self.assertEqual(sp.simplify(expr), 0)

    def test_curvature_limit_and_mass_shift(self):
        s, a, b, c, m = sp.symbols("s a b c m", positive=True)
        h = (a/s**2+b/s+c)*sp.exp(-m**2*s)
        d = -2*s*h.diff(s)/h
        self.assertEqual(sp.simplify(sp.limit((4-d)/s, s, 0)-2*(b/a-m**2)), 0)

    def test_direct_filters_entropy_and_difference(self):
        for s in (.02, .5, 2, 12):
            def evaluate(t):
                return spectrum([0, .3, 2, 9], t, [.25, 2, 3, 1])
            r = evaluate(s)
            eps = 1e-5
            flow = (evaluate(s*np.exp(eps)).dimension -
                    evaluate(s*np.exp(-eps)).dimension)/(2*eps)
            d = r.dimension
            self.assertAlmostEqual(r.flow, flow)
            self.assertAlmostEqual(r.entropy-r.log_heat, d/2)
            self.assertAlmostEqual(r.f, 1-d/4)
            self.assertAlmostEqual(r.g, d*(4-d)/8+flow/4)

    def test_trace_rescaling_and_underflow(self):
        a, b = [spectrum([1000, 1001], 2, [c, 2*c]) for c in (1, 7)]
        self.assertAlmostEqual(b.entropy-a.entropy, np.log(7))
        self.assertAlmostEqual(b.log_heat-a.log_heat, np.log(7))
        self.assertAlmostEqual(a.fisher, b.fisher)
        self.assertAlmostEqual(a.dimension, b.dimension)

    def test_graph(self):
        p = np.array([[1, 0], [.6, .4], [0, 1]])
        L = information_laplacian(p, .2)
        np.testing.assert_allclose(L.sum(axis=1), 0, atol=1e-14)
        self.assertGreaterEqual(np.linalg.eigvalsh(L).min(), -1e-12)
        np.testing.assert_allclose(information_laplacian(p[::-1, ::-1], .2), L[::-1, ::-1])

    def test_signature_ambiguity(self):
        # eta and gamma anticommute. Either assignment gives the same L.
        eta = np.diag([1, -1])
        gamma = np.array([[0, 1], [1, 0]])
        for a, b in [(1, 2), (2, 1)]:
            D = a*eta + 1j*b*gamma
            adj = D.conj().T
            np.testing.assert_allclose((adj@D+D@adj)/2, 5*np.eye(2))
            np.testing.assert_allclose(D@D, (a*a-b*b)*np.eye(2))

    def test_constant_shift_preserves_state_entropy(self):
        a = spectrum([0, 2, 3], .4)
        b = spectrum([5, 7, 8], .4)
        self.assertAlmostEqual(a.entropy, b.entropy)
        self.assertAlmostEqual(a.fisher, b.fisher)
        self.assertAlmostEqual(b.dimension-a.dimension, 4)

    def test_all_four_axis_splits(self):
        x = np.array([[0, 1], [1, 0]])
        y = np.array([[0, -1j], [1j, 0]])
        z = np.diag([1, -1])
        gamma = [np.kron(z, np.eye(2))] + [np.kron(x, a) for a in (x, y, z)]
        eye = np.eye(4)
        for mask in range(16):
            t = [i for i in range(4) if mask & (1 << i)]
            c = [i for i in range(4) if i not in t]
            block = t if len(t) % 2 else c
            k = len(block)
            eta = (1j**(k*(k-1)//2))*eye
            for i in block:
                eta = eta @ gamma[i]
            D = sum((1 if i in t else 1j)*(i+1)*g for i, g in enumerate(gamma))
            adj = D.conj().T
            signed = sum((1 if i in t else -1)*(i+1)**2 for i in range(4))
            np.testing.assert_allclose(eta @ eta, eye)
            np.testing.assert_allclose(eta.conj().T, eta)
            np.testing.assert_allclose(eta @ D @ eta, adj)
            np.testing.assert_allclose(D @ D, signed*eye)
            np.testing.assert_allclose((D @ adj + adj @ D)/2, 30*eye)

    def test_reject_invalid(self):
        for args in [([], 1), ([-1], 1), ([1], 0), ([1], 1, [0])]:
            with self.assertRaises(ValueError):
                spectrum(*args)
        with self.assertRaises(ValueError):
            information_laplacian([[.2, .2]], 1)


if __name__ == "__main__":
    unittest.main()
