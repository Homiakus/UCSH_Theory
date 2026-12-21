"""Tests for UCSH 5.9: threshold-matched two-loop gauge unification."""
import unittest
import numpy as np

from sm_rg_running import ALPHA_S_MZ, M_PL
from sm_thresholds import (
    DELTA_B_HIGGSINO,
    DELTA_B_SIGMA3,
    DELTA_B_SIGMA8,
    find_unification_gap,
    solve_octet_threshold,
)


class SMThresholdsTests(unittest.TestCase):
    def test_anomaly_free_threshold_deltas(self):
        # All added states are Majorana/vector-like (zero U(1)_Y anomaly contribution).
        self.assertEqual(DELTA_B_SIGMA3[0], 0.0)
        self.assertEqual(DELTA_B_SIGMA8[0], 0.0)
        self.assertAlmostEqual(DELTA_B_SIGMA3[1], 4.0 / 3.0, places=14)
        self.assertAlmostEqual(DELTA_B_SIGMA8[2], 2.0, places=14)
        self.assertAlmostEqual(DELTA_B_HIGGSINO[0], 2.0 / 5.0, places=14)

    def test_minimal_split_unification_closes_gap(self):
        # With M_3 = M_H = 1 TeV, exact 2-loop unification fixes M_8 ~ 10 TeV
        # safely above the proton-decay bound and below M_Pl.
        res = solve_octet_threshold(m_sigma3=1e3, m_higgsino=1e3, two_loop=True, steps=2000)
        self.assertIsNotNone(res)
        self.assertLess(abs(res["rel_gap"]), 1e-4)
        self.assertGreater(res["m_gut"], 1e15)
        self.assertLess(res["m_gut"], M_PL)
        self.assertGreater(res["alpha_gut_inv"], 25.0)
        print(f"2-loop split unification: M_3=M_H=1 TeV, M_8={res['m_sigma8']:.3e} GeV, "
              f"M_GUT={res['m_gut']:.3e} GeV, a_GUT^-1={res['alpha_gut_inv']:.3f}, "
              f"gap={100*res['rel_gap']:+.4f}%")

    def test_alpha_s_sensitivity(self):
        # Vary PDG alpha_s(M_Z) by +-0.0009 around the exact unification point.
        base = solve_octet_threshold(m_sigma3=1e3, m_higgsino=1e3, two_loop=True, steps=1500)
        m8 = base["m_sigma8"]
        lo = find_unification_gap(1e3, m8, m_higgsino=1e3, alpha_s_mz=ALPHA_S_MZ - 0.0009, steps=1500)
        hi = find_unification_gap(1e3, m8, m_higgsino=1e3, alpha_s_mz=ALPHA_S_MZ + 0.0009, steps=1500)
        self.assertGreater(lo["rel_gap"], hi["rel_gap"])
        self.assertLess(abs(lo["rel_gap"]), 0.02)
        self.assertLess(abs(hi["rel_gap"]), 0.02)
        print(f"alpha_s sensitivity at M_8: [{100*hi['rel_gap']:+.3f}%, {100*lo['rel_gap']:+.3f}%]")

    def test_no_unification_if_thresholds_decoupled_above_gut(self):
        # Moving thresholds to M_Pl recovers the minimal-SM -11.60% gap.
        res = find_unification_gap(M_PL, M_PL, two_loop=True, steps=2000)
        self.assertAlmostEqual(res["rel_gap"], -0.1160, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
