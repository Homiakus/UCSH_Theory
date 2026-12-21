"""Tests for UCSH 5.4: Kallen-Lehmann, sum rule, Herglotz bound and UV ghost audit."""
import unittest
import mpmath as mp
import numpy as np

from multichannel_smatrix import RHO_YM, full_propagator
from spectral_causality import (
    _inv_d_mp,
    canonical_sum_rule_mp,
    causal_gluon_det,
    causal_gluon_propagator,
    find_uv_ghost_pole,
    gap_pole_data_mp,
    herglotz_margin,
    kallen_lehmann_eval_mp,
    spectral_density_mp,
)


class SpectralCausalityTests(unittest.TestCase):
    def test_kallen_lehmann_representation(self):
        with mp.workdps(30):
            poles, weights = gap_pole_data_mp()
            for z in (mp.mpf("-3"), mp.mpf("0.2"), mp.mpf("0.91"),
                      mp.mpc("1.5", "0.4"), mp.mpc("-1.0", "-2.0")):
                direct = _inv_d_mp(z)
                reconstructed = kallen_lehmann_eval_mp(z, poles=poles, weights=weights)
                err = max(abs(direct[i, j] - reconstructed[i, j])
                          for i in range(2) for j in range(2))
                self.assertLess(err, mp.mpf("1e-12"))

    def test_canonical_sum_rule_and_positivity(self):
        with mp.workdps(30):
            poles, weights = gap_pole_data_mp()
            # Positive semidefinite residue weights.
            for wj in weights:
                self.assertGreaterEqual(float(wj[0, 0]), 0.0)
                self.assertGreaterEqual(float(wj[1, 1]), 0.0)
                self.assertGreaterEqual(float(wj[0, 0] * wj[1, 1] - wj[0, 1] ** 2), -1e-12)
            # Positive definite continuum spectral density rho_R(s) for all s > 1.
            for s in (1.01, 1.2, 1.44, 2.0, 5.0, 20.0, 100.0):
                rho = np.array([[float(spectral_density_mp(mp.mpf(s))[i, j])
                                 for j in range(2)] for i in range(2)])
                self.assertGreater(np.linalg.eigvalsh(rho).min(), 0.0)
            # Exact sum rule: W_1 + W_2 + int_1^inf rho_R(s) ds = I_2.
            sr = canonical_sum_rule_mp(poles=poles, weights=weights)
            eye = mp.eye(2)
            err = max(abs(sr[i, j] - eye[i, j]) for i in range(2) for j in range(2))
            print(f"canonical sum rule error: {float(err):.3e}")
            self.assertLess(err, mp.mpf("1e-10"))

    def test_herglotz_zero_ghosts_on_physical_sheet(self):
        # Strictly negative Im(D(z)) everywhere in Im(z) > 0 rules out ALL complex poles!
        for re in (-100.0, -5.0, 0.0, 0.5, 0.9, 1.0, 2.0, 10.0, 100.0):
            for im in (1e-4, 1e-2, 0.5, 5.0, 50.0):
                margin = herglotz_margin(complex(re, im))
                self.assertLess(margin, -0.5 * im)

    def test_5_3_schwarz_violation_vs_causal_loop(self):
        # UCSH 5.3's constant-i gluon width is exact on-shell, but breaks Schwarz reflection.
        z = 2.0 + 0.7j
        r_53 = full_propagator(z)
        r_53_conj = full_propagator(z.conjugate())
        self.assertGreater(np.linalg.norm(r_53_conj - r_53.conj().T), 1e-2)

        # The analytic subtracted gluon loop restores exact Schwarz reflection.
        r_causal = causal_gluon_propagator(z)
        r_causal_conj = causal_gluon_propagator(z.conjugate())
        np.testing.assert_allclose(r_causal_conj, r_causal.conj().T, atol=1e-13, rtol=0)

        # And on the upper lip z = u + i0 (u > 0), Im(Sigma_g) matches UCSH 5.3 identically!
        for u in (0.5, 1.44, 3.0, 10.0):
            zc = u + 1e-11j
            sg = -(RHO_YM / (4.0 * np.pi)) * (zc ** 2) * np.log(-zc)
            self.assertAlmostEqual(sg.imag, 0.25 * RHO_YM * u ** 2, places=9)

    def test_uv_ghost_pole_in_causal_z2_log_model(self):
        # Diagnostic: because Sigma_g ~ -z^2 ln(-z) grows faster than -z,
        # the causal loop has NO negative-real tachyon, but inevitably creates
        # two complex-conjugate Lee-Wick poles on the physical sheet Im(z) > 0!
        self.assertGreater(causal_gluon_det(-100.0).real, 0.0)
        z_lw1 = find_uv_ghost_pole(99.0 + 57.0j)
        z_lw2 = find_uv_ghost_pole(100.5 + 56.0j)
        self.assertIsNotNone(z_lw1)
        self.assertIsNotNone(z_lw2)
        for z_lw in (z_lw1, z_lw2):
            self.assertGreater(z_lw.imag, 50.0)
            self.assertLess(abs(causal_gluon_det(z_lw)), 1e-10)
            # Schwarz conjugate is also a pole.
            self.assertLess(abs(causal_gluon_det(z_lw.conjugate())), 1e-10)
        print(f"Physical-sheet Lee-Wick poles: {z_lw1.real:.4f}+{z_lw1.imag:.4f}i, "
              f"{z_lw2.real:.4f}+{z_lw2.imag:.4f}i")


if __name__ == "__main__":
    unittest.main(verbosity=2)
