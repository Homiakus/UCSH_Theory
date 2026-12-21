"""Tests for UCSH 5.5: soft UV form factor removes Lee-Wick poles."""
import unittest
import mpmath as mp
import numpy as np

from multichannel_smatrix import RHO_YM
from uv_completion import (
    rho_gluon_soft,
    sigma_gluon_soft,
    uv_complete_inverse,
    uv_complete_propagator,
    uv_complete_s_matrix,
)


class UVCompletionTests(unittest.TestCase):
    def test_closed_form_matches_dispersion_integral(self):
        # Verify Sigma_g(z) against direct numerical quadrature of (z/pi) int rho_g(s)/(s(s-z)) ds.
        L = 10.0
        for z in (mp.mpf("-20"), mp.mpf("-10"), mp.mpf("-2"), mp.mpc("3", "2"), mp.mpc("15", "7")):
            def integrand(s):
                rho = 0.25 * RHO_YM * (s ** 2) / (1 + s / L) ** 2
                return rho / (s * (s - z))
            num = (z / mp.pi) * mp.quad(integrand, [0, 1, L, 10 * L, mp.inf])
            ana = sigma_gluon_soft(complex(z), uv_scale=L)
            self.assertLess(abs(complex(num) - ana), 1e-11)

    def test_schwarz_reflection_and_on_shell_cut(self):
        L = 10.0
        for z in (0.5 + 0.3j, 2.0 + 0.7j, -10.0 + 0.1j, 100.0 + 50.0j):
            r = uv_complete_propagator(z, uv_scale=L)
            rc = uv_complete_propagator(z.conjugate(), uv_scale=L)
            np.testing.assert_allclose(rc, r.conj().T, atol=1e-12, rtol=0)
        for u in (0.2, 1.0, 2.0, 10.0, 100.0):
            sg = sigma_gluon_soft(u + 1e-11j, uv_scale=L)
            self.assertAlmostEqual(sg.imag, rho_gluon_soft(u, uv_scale=L), places=9)

    def test_herglotz_zero_lee_wick_ghosts_everywhere(self):
        # Strict Herglotz bound Im D_uv(z) < -Im(z) I_2 across the entire upper half-plane,
        # including the region |z| ~ 114 where UCSH 5.4 had two Lee-Wick poles!
        L = 10.0
        for re in (-1e4, -100.0, -10.0, 0.0, 1.0, 99.0, 100.0, 1e3, 1e5):
            for im in (1e-4, 0.1, 1.0, 56.5, 500.0, 1e4):
                d = uv_complete_inverse(complex(re, im), uv_scale=L)
                im_d = (d - d.conj().T) / (2j)
                max_eig = float(np.linalg.eigvalsh(im_d).max())
                self.assertLess(max_eig, -im)
        # No tachyons on negative real axis either: D_uv(z) > 0 for all z <= 0.
        for z in (-1e6, -1000.0, -10.0, -1.0, 0.0):
            d = uv_complete_inverse(z, uv_scale=L).real
            self.assertGreater(np.linalg.eigvalsh(d).min(), 0.0)

    def test_exact_4x4_unitarity_with_soft_form_factor(self):
        L = 10.0
        for u in (0.2, 0.8):
            s = uv_complete_s_matrix(u, uv_scale=L)
            self.assertEqual(s.shape, (2, 2))
            np.testing.assert_allclose(s.conj().T @ s, np.eye(2), atol=1e-10, rtol=0)
        for u in (1.01, 1.44, 2.0, 10.0, 100.0, 1e4):
            s = uv_complete_s_matrix(u, uv_scale=L)
            self.assertEqual(s.shape, (4, 4))
            np.testing.assert_allclose(s.conj().T @ s, np.eye(4), atol=1e-9, rtol=0)
            np.testing.assert_allclose(s, s.T, atol=1e-9, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
