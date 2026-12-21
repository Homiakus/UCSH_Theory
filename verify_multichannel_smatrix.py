"""Tests for UCSH 5.3: 4x4 unitary (gluon + continuum) S-matrix and resonances."""
import unittest
import numpy as np

from multichannel_smatrix import (
    branching_fractions,
    coupled_s_matrix,
    find_resonance_pole,
    transition_matrix,
)


class MultichannelSMatrixTests(unittest.TestCase):
    def test_elastic_unitarity_below_threshold(self):
        for u in (0.05, 0.3, 0.7, 0.9, 0.99):
            s = coupled_s_matrix(u)
            self.assertEqual(s.shape, (2, 2))
            np.testing.assert_allclose(s.conj().T @ s, np.eye(2), atol=1e-11, rtol=0)
            p_gg, p_gc = branching_fractions(u)
            self.assertAlmostEqual(p_gg, 1.0, places=11)
            self.assertEqual(p_gc, 0.0)

    def test_full_4x4_unitarity_above_threshold(self):
        for u in (1.001, 1.05, 1.44, 2.0, 3.0, 10.0, 100.0, 1000.0):
            s = coupled_s_matrix(u)
            self.assertEqual(s.shape, (4, 4))
            np.testing.assert_allclose(s.conj().T @ s, np.eye(4), atol=1e-9, rtol=0)
            np.testing.assert_allclose(s @ s.conj().T, np.eye(4), atol=1e-9, rtol=0)

    def test_inelasticity_and_probability_conservation(self):
        samples = []
        for u in (1.01, 1.44, 2.0, 4.0, 10.0, 50.0):
            s = coupled_s_matrix(u)
            s_gg, s_cg = s[:2, :2], s[2:, :2]
            inelastic = np.eye(2) - s_gg.conj().T @ s_gg
            np.testing.assert_allclose(inelastic, s_cg.conj().T @ s_cg, atol=1e-10, rtol=0)
            self.assertGreaterEqual(np.linalg.eigvalsh(inelastic).min(), -1e-11)
            p_gg, p_gc = branching_fractions(u)
            self.assertAlmostEqual(p_gg + p_gc, 1.0, places=10)
            self.assertGreater(p_gc, 0.0)
            samples.append((u, p_gg, p_gc))
        print("u, P(g->g), P(g->continuum):")
        for u, pg, pc in samples:
            print(f"  u={u:6.2f}  P_gg={pg:.6f}  P_gc={pc:.6f}")

    def test_resonance_poles_move_to_physical_lower_half_plane(self):
        # The two real subthreshold poles (0.860391, 0.961759) become physical
        # Breit-Wigner resonances with Im(z) < 0 once the 2-gluon channel opens.
        for z0 in (0.860391, 0.961759):
            z_res = find_resonance_pole(z0)
            self.assertLess(z_res.imag, -1e-4)
            self.assertGreater(z_res.real, 0.8)
            self.assertLess(z_res.real, 1.0)
            print(f"gap pole {z0:.6f} -> resonance {z_res.real:.6f} {z_res.imag:+.6f}i")

    def test_coupling_rank_and_symmetry(self):
        # Transition matrix W has rank 2 below threshold and full column rank 2 above.
        w_sub = transition_matrix(0.5)
        w_sup = transition_matrix(2.0)
        self.assertEqual(w_sub.shape, (2, 2))
        self.assertEqual(w_sup.shape, (4, 2))
        self.assertEqual(np.linalg.matrix_rank(w_sup), 2)
        # S-matrix is symmetric (time-reversal invariant) for real symmetric M, C.
        s = coupled_s_matrix(2.5)
        np.testing.assert_allclose(s, s.T, atol=1e-11, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
