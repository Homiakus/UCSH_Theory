"""Tests for UCSH 5.7: Standard Model SU(3)xSU(2)xU(1) product & anomalies."""
import unittest
import numpy as np

from gauge_mixing import forward_event
from sm_gauge_product import (
    cross_channel_amplitude,
    electroweak_couplings,
    gauge_group_cut_block,
    sm_anomalies,
)


class SMGaugeProductTests(unittest.TestCase):
    def test_electroweak_rotation_and_mixing(self):
        # Degenerate couplings: zero tree-level Z-gamma mixing.
        m_deg = electroweak_couplings(0.5, 0.5, sin2_tw=0.2312)
        np.testing.assert_allclose(m_deg, 0.5 * np.eye(2), atol=1e-14)
        # Non-degenerate couplings: exact off-diagonal (g_W - g_B) * sqrt(s2 * c2).
        gw, gb, s2 = 0.65, 0.35, 0.2312
        m = electroweak_couplings(gw, gb, sin2_tw=s2)
        expected_off = (gw - gb) * np.sqrt(s2 * (1.0 - s2))
        self.assertAlmostEqual(m[0, 1], expected_off, places=14)
        self.assertAlmostEqual(m[1, 0], expected_off, places=14)
        # Trace and determinant are rotation invariants.
        self.assertAlmostEqual(np.trace(m), gw + gb, places=14)
        self.assertAlmostEqual(np.linalg.det(m), gw * gb, places=14)

    def test_cross_channel_ward_and_bose_symmetry(self):
        rng = np.random.default_rng(507)
        worst_ward = 0.0
        for _ in range(24):
            p, a, _ = forward_event(rng.uniform(0.3, 2.5) + 1e-8j, rng.uniform(0.2, 2.8))
            a *= rng.normal(size=(4, 1))
            a[:, 2] = rng.normal(size=4)
            ref = cross_channel_amplitude(p, a, 1.2, 0.35)
            # Bose symmetry under swapping (0,1) or (2,3).
            self.assertLess(abs(ref - cross_channel_amplitude(p[[1, 0, 2, 3]], a[[1, 0, 2, 3]], 1.2, 0.35)), 1e-12)
            self.assertLess(abs(ref - cross_channel_amplitude(p[[0, 1, 3, 2]], a[[0, 1, 3, 2]], 1.2, 0.35)), 1e-12)
            # Ward identities for all 4 external legs (2 gluons + 2 photons).
            for i in range(4):
                v = a.copy()
                v[i] = p[i]
                worst_ward = max(worst_ward, abs(cross_channel_amplitude(p, v, 1.2, 0.35)))
        print(f"SM cross-channel (gg -> gamma gamma) max Ward residual: {worst_ward:.3e}")
        self.assertLess(worst_ward, 1e-12)

    def test_6x6_cross_group_positivity_and_rank(self):
        for u in (1.05, 1.44, 2.5, 10.0, 100.0):
            blk = gauge_group_cut_block(u)
            self.assertEqual(blk.shape, (6, 6))
            eigs = np.linalg.eigvalsh(blk)
            self.assertGreaterEqual(eigs.min(), -1e-12)
            self.assertEqual(np.linalg.matrix_rank(blk, tol=1e-10), 2)

    def test_standard_model_anomaly_cancellation(self):
        for n_gen in (1, 3):
            anom = sm_anomalies(n_gen=n_gen)
            for key in ("SU3^3", "SU3^2_U1", "SU2^2_U1", "U1^3", "grav^2_U1"):
                self.assertAlmostEqual(anom[key], 0.0, places=14, msg=f"{key} failed for {n_gen} gen")
            # Witten SU(2)_L global anomaly requires an even number of doublets.
            self.assertEqual(anom["SU2_doublets"] % 2, 0)
            self.assertEqual(anom["SU2_doublets"], 4 * n_gen)


if __name__ == "__main__":
    unittest.main(verbosity=2)
