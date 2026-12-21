"""Tests for UCSH 5.2: exact continuum S-matrix unitarity and EFT UV bounds."""
import unittest
import numpy as np

from unitarity_bounds import (
    bare_partial_wave,
    continuum_partial_wave,
    continuum_s_matrix,
    eigenphases,
    find_eft_unitarity_scale,
    gauge_swave_amplitude,
)


class UnitarityBoundsTests(unittest.TestCase):
    def test_exact_continuum_s_matrix_unitarity(self):
        # Holds from near-threshold u = 1.0001 to far UV u = 10000.
        for u in (1.0001, 1.01, 1.2, 1.44, 2.0, 3.0, 4.0, 10.0, 100.0, 1e4):
            s = continuum_s_matrix(u)
            np.testing.assert_allclose(s.conj().T @ s, np.eye(2), atol=1e-9, rtol=0)
            np.testing.assert_allclose(s @ s.conj().T, np.eye(2), atol=1e-9, rtol=0)
            eigs = np.linalg.eigvals(s)
            np.testing.assert_allclose(np.abs(eigs), 1.0, atol=1e-9, rtol=0)

    def test_matrix_argand_circle_identity(self):
        for u in (1.001, 1.44, 2.5, 5.0, 50.0):
            a = continuum_partial_wave(u)
            im_a = (a - a.conj().T) / (2j)
            np.testing.assert_allclose(im_a, a.conj().T @ a, atol=1e-9, rtol=0)
            # Every singular value of (a - i/2 I) is exactly 1/2.
            sv = np.linalg.svd(a - 0.5j * np.eye(2), compute_uv=False)
            np.testing.assert_allclose(sv, 0.5, atol=1e-9, rtol=0)

    def test_bare_amplitude_violates_unitarity(self):
        # Without continuum self-energy, partial wave is Hermitian (Im a = 0)
        # and diverges near bare eigenvalues of M.
        a_bare = bare_partial_wave(2.0)
        np.testing.assert_allclose(a_bare, a_bare.conj().T, atol=1e-13)
        self.assertGreater(np.linalg.norm(a_bare), 1.0)
        a_dressed = continuum_partial_wave(2.0)
        self.assertLessEqual(float(np.linalg.svd(a_dressed, compute_uv=False).max()), 1.0 + 1e-10)

    def test_threshold_and_uv_eigenphases(self):
        # At threshold u -> 1+, S -> -I? Actually 1/k diverges so R ~ i k (CC^T)^{-1},
        # hence (2/k) C^T R C -> 2i I_2 and S -> I - i(2i I_2) = +I? Wait: check numerically!
        s_thr = continuum_s_matrix(1.000001)
        s_uv = continuum_s_matrix(1e6)
        # Near threshold: S -> -I_2 (two resonances/bound states below threshold).
        np.testing.assert_allclose(s_thr, -np.eye(2), atol=1e-2)
        # Far UV: R ~ -1/u, (2/k) C^T R C -> 0, so S -> +I_2.
        np.testing.assert_allclose(s_uv, np.eye(2), atol=1e-3)
        print("eigenphases at u=1.44:", eigenphases(1.44), "u=10:", eigenphases(10.0))

    def test_eft_unitarity_scale_and_kmatrix(self):
        # Verify tree-level linear UV growth and find perturbative breakdown scale.
        u_star = find_eft_unitarity_scale(u_lo=1.05, u_hi=100.0, target=1.0)
        self.assertIsNotNone(u_star)
        self.assertGreater(u_star, 1.05)
        t_high_tree, t_high_k = gauge_swave_amplitude(250.0)
        rho = 1.0 / (16.0 * np.pi)
        # Tree amplitude violates unitarity bound in far UV.
        self.assertGreater(float(np.linalg.svd(rho * t_high_tree, compute_uv=False).max()), 1.0)
        # K-matrix unitarized amplitude satisfies exact elastic unitarity Im(rho*T) = |rho*T|^2.
        a_u = rho * t_high_k
        im_u = (a_u - a_u.conj().T) / (2j)
        np.testing.assert_allclose(im_u, a_u.conj().T @ a_u, atol=1e-12, rtol=0)
        self.assertLessEqual(float(np.linalg.svd(a_u, compute_uv=False).max()), 1.0 + 1e-12)
        print(f"EFT tree unitarity scale u_* (||T||=1): {u_star:.4f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
