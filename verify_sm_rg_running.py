"""Tests for UCSH 5.8: 1-loop and 2-loop SM gauge coupling RG evolution."""
import unittest
import numpy as np

from sm_rg_running import (
    ALPHA_EM_INV_MZ,
    M_PL,
    M_Z,
    alpha_em_inv_from_g,
    find_12_crossing,
    integrate_rge,
    mz_couplings,
    one_loop_analytic,
)


class SMRGRunningTests(unittest.TestCase):
    def test_mz_electroweak_identity(self):
        g0 = mz_couplings()
        self.assertAlmostEqual(alpha_em_inv_from_g(g0), ALPHA_EM_INV_MZ, places=12)

    def test_one_loop_rk4_matches_analytic(self):
        t_max = np.log(M_PL / M_Z)
        ts, states = integrate_rge(t_max, steps=2000, two_loop=False)
        for idx in (0, 500, 1000, 1500, 2000):
            num = 4.0 * np.pi / (states[idx, :3] ** 2)
            ana = one_loop_analytic(ts[idx])
            np.testing.assert_allclose(num, ana, atol=1e-10, rtol=1e-10)

    def test_asymptotic_freedom_and_no_landau_pole_below_planck(self):
        t_max = np.log(M_PL / M_Z)
        _, states = integrate_rge(t_max, steps=2000, two_loop=True)
        a_inv = 4.0 * np.pi / (states[:, :3] ** 2)
        # All inverse couplings remain strictly positive up to M_Pl (minimum is alpha_3^{-1}(M_Z) ~ 8.48).
        self.assertGreater(a_inv.min(), 8.0)
        # U(1) grows (alpha_1^{-1} decreases); SU(2) and SU(3) are asymptotically free.
        self.assertLess(a_inv[-1, 0], a_inv[0, 0])
        self.assertGreater(a_inv[-1, 1], a_inv[0, 1])
        self.assertGreater(a_inv[-1, 2], a_inv[0, 2])

    def test_minimal_sm_non_unification_gap(self):
        c1 = find_12_crossing(two_loop=False)
        c2 = find_12_crossing(two_loop=True)
        print(f"1-loop (1,2) crossing: mu={c1['mu_gev']:.3e} GeV, "
              f"a12^-1={c1['alpha12_inv']:.3f}, a3^-1={c1['alpha3_inv']:.3f}, "
              f"gap={100*c1['rel_gap_3']:+.2f}%")
        print(f"2-loop (1,2) crossing: mu={c2['mu_gev']:.3e} GeV, "
              f"a12^-1={c2['alpha12_inv']:.3f}, a3^-1={c2['alpha3_inv']:.3f}, "
              f"gap={100*c2['rel_gap_3']:+.2f}%")
        # Crossing occurs near 10^13 GeV; minimal SM misses exact unification by ~20%.
        self.assertGreater(c2["mu_gev"], 1e12)
        self.assertLess(c2["mu_gev"], 1e15)
        self.assertLess(abs(c2["alpha3_inv"] - c2["alpha12_inv"]), abs(c1["alpha3_inv"] - c1["alpha12_inv"]) + 5.0)
        self.assertGreater(abs(c2["rel_gap_3"]), 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
