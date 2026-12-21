"""Tests for UCSH 6.1: Higgs quartic running, metastability and portal stabilization."""
import unittest
import numpy as np

from higgs_stability import (
    LAMBDA_MZ,
    Y_T_MZ,
    critical_portal_coupling,
    instability_scale,
    integrate_higgs,
)


class HiggsStabilityTests(unittest.TestCase):
    def test_minimal_sm_instability_scale(self):
        mu_inst = instability_scale()
        self.assertIsNotNone(mu_inst)
        # Textbook 1-loop/hybrid SM instability scale sits around 10^8 - 10^12 GeV.
        self.assertGreater(mu_inst, 1e7)
        self.assertLess(mu_inst, 1e13)
        print(f"SM Higgs instability scale (lambda=0): mu_inst = {mu_inst:.3e} GeV "
              f"(lambda(M_Z) = {LAMBDA_MZ:.4f})")

    def test_top_yukawa_sensitivity(self):
        # Slightly smaller y_t raises the instability scale sharply; larger y_t lowers it.
        mu_lo = instability_scale(yt_mz=Y_T_MZ - 0.02)
        mu_hi = instability_scale(yt_mz=Y_T_MZ + 0.02)
        self.assertIsNotNone(mu_hi)
        if mu_lo is not None:
            self.assertGreater(mu_lo, mu_hi * 10.0)
        print(f"y_t sensitivity: mu(y_t-0.02)={mu_lo}, mu(y_t+0.02)={mu_hi:.3e} GeV")

    def test_portal_stabilization_threshold(self):
        k_crit = critical_portal_coupling(steps=1200)
        self.assertGreater(k_crit, 0.1)
        self.assertLess(k_crit, 2.0)
        self.assertIsNotNone(instability_scale(portal_k=0.9 * k_crit, steps=1200))
        self.assertIsNone(instability_scale(portal_k=1.05 * k_crit, steps=1200))
        # Verify lambda stays strictly positive and perturbative up to M_Pl at 1.05 * k_crit.
        _, states = integrate_higgs(portal_k=1.05 * k_crit, steps=1200)
        lam = states[:, 4]
        self.assertGreater(lam.min(), 0.0)
        self.assertLess(lam.max(), 4.0 * np.pi)
        print(f"Critical scalar portal coupling for stability to M_Pl: kappa_crit = {k_crit:.4f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
