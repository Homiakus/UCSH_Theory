"""Tests for UCSH 6.2: Bianchi I anisotropy and ghost-free Herglotz graviton."""
import unittest
import mpmath as mp
import numpy as np

from anisotropic_gravity import (
    bianchi_discrepancy_density,
    graviton_inverse,
    graviton_propagator,
    kasner_rates,
    tensor_self_energy_soft,
)


class AnisotropicGravityTests(unittest.TestCase):
    def test_kasner_constraints_and_shear_identity(self):
        # Exact Kasner triple: p = (-1/3, 2/3, 2/3) obeys sum p = sum p^2 = 1.
        p = np.array([-1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0])
        self.assertAlmostEqual(float(np.sum(p)), 1.0, places=14)
        self.assertAlmostEqual(float(np.sum(p ** 2)), 1.0, places=14)
        t = 1.7
        h_i, h_mean, sigma2 = kasner_rates(p, t)
        # Vacuum Hamiltonian constraint: 3 H^2 - sigma^2 = 0.
        self.assertAlmostEqual(3.0 * h_mean ** 2 - sigma2, 0.0, places=14)
        # Anisotropic Raychaudhuri equation: H_i' + 3 H H_i = 0 (since H_i' = -p_i / t^2).
        dh_i = -p / (t ** 2)
        np.testing.assert_allclose(dh_i + 3.0 * h_mean * h_i, 0.0, atol=1e-14)
        # Shear decomposition: sum H_i^2 = 3 H^2 + 2 sigma^2.
        self.assertAlmostEqual(float(np.sum(h_i ** 2)), 3.0 * h_mean ** 2 + 2.0 * sigma2, places=14)
        # Isotropic limit reproduces Section 7's -(3/(16 pi^2)) H^2.
        iso = bianchi_discrepancy_density([2.0, 2.0, 2.0])
        self.assertAlmostEqual(iso, -3.0 * 4.0 / (16.0 * np.pi ** 2), places=14)

    def test_tensor_self_energy_matches_dispersion_integral(self):
        alpha, L = 0.05, 10.0
        for z in (mp.mpf("-20"), mp.mpf("-10"), mp.mpf("-2"), mp.mpc("3", "2"), mp.mpc("15", "7")):
            def integrand(s):
                return alpha / ((1 + s / L) ** 3 * (s - z))
            num = (z / mp.pi) * mp.quad(integrand, [0, 1, L, 10 * L, mp.inf])
            ana = tensor_self_energy_soft(complex(z), alpha=alpha, uv_scale=L)
            self.assertLess(abs(complex(num) - ana), 1e-11)

    def test_graviton_massless_pole_and_herglotz_causality(self):
        alpha, L = 0.05, 10.0
        # Canonical massless graviton residue at z = 0: lim_{z->0} (-z) G_h(z) = +1.
        eps = 1e-8
        self.assertAlmostEqual((-eps * graviton_propagator(eps, alpha=alpha, uv_scale=L)).real, 1.0, places=7)
        # Schwarz reflection.
        z = 4.0 + 1.5j
        self.assertAlmostEqual(
            graviton_propagator(z.conjugate(), alpha=alpha, uv_scale=L),
            graviton_propagator(z, alpha=alpha, uv_scale=L).conjugate(),
            places=12,
        )
        # On-shell positive tensor cut: Im Pi_h(u + i0) = alpha * u / (1 + u/L)^3 > 0.
        for u in (0.5, 2.0, 10.0, 50.0):
            pi_val = tensor_self_energy_soft(u + 1e-11j, alpha=alpha, uv_scale=L)
            self.assertAlmostEqual(pi_val.imag, alpha * u / (1.0 + u / L) ** 3, places=9)
        # Strict Herglotz bound on the ENTIRE upper half-plane (no ghosts, no Lee-Wick poles).
        for re in (-1e4, -10.0, 0.0, 2.0, 100.0, 1e4):
            for im in (1e-4, 0.1, 1.0, 50.0, 1e4):
                pi_val = tensor_self_energy_soft(complex(re, im), alpha=alpha, uv_scale=L)
                self.assertGreater(pi_val.imag, 0.0)
        # No tachyons on the negative real axis: D_h(z) > 0 for all z < 0.
        for z in (-1e5, -100.0, -10.0, -1.0, -1e-3):
            self.assertGreater(graviton_inverse(z, alpha=alpha, uv_scale=L).real, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
