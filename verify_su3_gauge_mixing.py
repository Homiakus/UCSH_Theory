"""Tests for UCSH 5.6: SU(3) QCD color extension (1, 8_S via d^{abc}, 8_A via f^{abc})."""
from itertools import permutations, product
import unittest
import numpy as np

from gauge_mixing import forward_event
from su3_gauge_mixing import (
    D_SU3,
    F_SU3,
    su3_adjoint_8a_amplitude,
    su3_color_factor,
    su3_symmetric_amplitude,
)


class SU3GaugeMixingTests(unittest.TestCase):
    def test_su3_algebra_casimirs_and_symmetries(self):
        # Antisymmetry of f and total symmetry of d.
        np.testing.assert_allclose(F_SU3, -np.swapaxes(F_SU3, 0, 1), atol=1e-14)
        np.testing.assert_allclose(D_SU3, np.swapaxes(D_SU3, 0, 1), atol=1e-14)
        np.testing.assert_allclose(D_SU3, np.swapaxes(D_SU3, 1, 2), atol=1e-14)
        # Exact Casimir contractions: f^{acd} f^{bcd} = 3 delta^{ab}, d^{acd} d^{bcd} = (5/3) delta^{ab}.
        ff = np.einsum("acd,bcd->ab", F_SU3, F_SU3)
        dd = np.einsum("acd,bcd->ab", D_SU3, D_SU3)
        np.testing.assert_allclose(ff, 3.0 * np.eye(8), atol=1e-13)
        np.testing.assert_allclose(dd, (5.0 / 3.0) * np.eye(8), atol=1e-13)
        # Exact Jacobi identity for f^{abc}.
        jac = (
            np.einsum("abe,ecd->abcd", F_SU3, F_SU3)
            + np.einsum("bce,ead->abcd", F_SU3, F_SU3)
            + np.einsum("cae,ebd->abcd", F_SU3, F_SU3)
        )
        np.testing.assert_allclose(jac, 0.0, atol=1e-13)

    def test_8s_symmetric_octet_ward_crossing_and_positivity(self):
        rng = np.random.default_rng(303)
        worst_ward = 0.0
        for _ in range(20):
            p, a, _ = forward_event(rng.uniform(0.3, 1.8) + 1e-8j, rng.uniform(0.2, 2.8))
            a *= rng.normal(size=(4, 1))
            a[:, 2] = rng.normal(size=4)
            c = rng.normal(size=(4, 8))
            for i in range(4):
                v = a.copy()
                v[i] = p[i]
                worst_ward = max(worst_ward, abs(su3_symmetric_amplitude(p, v, c, rep="8S")))
        self.assertLess(worst_ward, 1e-11)

        # Full 24-permutation Bose symmetry.
        p, a, _ = forward_event(1.1 + 1e-8j, 0.75)
        a[:, 2] = [0.2, -0.3, 0.5, 0.7]
        c = rng.normal(size=(4, 8))
        ref = su3_symmetric_amplitude(p, a, c, rep="8S")
        for perm in permutations(range(4)):
            idx = list(perm)
            self.assertLess(abs(ref - su3_symmetric_amplitude(p[idx], a[idx], c[idx], rep="8S")), 1e-11)

        # Forward block in 8_S with c1 = c3 = e_1, c2 = c4 = e_2 (d^{123}=0, d^{118}=d^{228}=1/sqrt(3)):
        # use c1 = c3 = e_1, c2 = c4 = e_8 where d^{181} = 1/sqrt(3) > 0!
        basis = np.eye(4)[[1, 2]]
        e1, e8 = np.eye(8)[0], np.eye(8)[7]
        c_fwd = np.array([e1, e8, e1, e8])
        col_s = su3_color_factor(e1, e8, e1, e8, rep="8S")
        self.assertAlmostEqual(col_s, 1.0 / 3.0, places=12)
        p, _, _ = forward_event(np.sqrt(1.44 / 4.0) + 1e-10j, 0.0)
        t = np.array([
            su3_symmetric_amplitude(p, basis[list(ix)], c_fwd, rep="8S")
            for ix in product((0, 1), repeat=4)
        ]).reshape(4, 4)
        cut = (t - t.conj().T) / 1j
        eigs = np.linalg.eigvalsh(cut)
        self.assertGreaterEqual(eigs.min(), -1e-9)
        self.assertEqual(np.linalg.matrix_rank(cut, tol=1e-8), 2)
        print(f"SU(3) 8_S forward cut eigenvalues at u=1.44: {np.round(eigs, 6)}, Ward={worst_ward:.2e}")

    def test_8a_antisymmetric_octet_krein_sign(self):
        # In 8_A (f^{abc}), the exact same Minkowski electric/magnetic opposite sign holds!
        basis = np.eye(4)[[1, 2]]
        e1, e2 = np.eye(8)[0], np.eye(8)[1]
        c_fwd = np.array([e1, e2, e1, e2])
        p, _, _ = forward_event(np.sqrt(1.44 / 4.0) + 1e-10j, 0.0)
        t = np.array([
            su3_adjoint_8a_amplitude(p, basis[list(ix)], c_fwd)
            for ix in product((0, 1), repeat=4)
        ]).reshape(4, 4)
        cut = (t - t.conj().T) / 1j
        eigs = np.linalg.eigvalsh(cut)
        self.assertLess(eigs.min(), -1.0)
        self.assertGreater(eigs.max(), 1.0)
        self.assertAlmostEqual(float(eigs.min() + eigs.max()), 0.0, places=9)
        print(f"SU(3) 8_A forward cut eigenvalues at u=1.44: {np.round(eigs, 6)}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
