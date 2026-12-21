"""Tests for UCSH 5.1: gauge-invariant nonlinear SU(2) coupled continuum model."""
from itertools import permutations, product
import unittest
import numpy as np

from gauge_mixing import (
    adjoint_amplitude,
    amplitude,
    combined_forward_cut,
    critical_mixing_strength,
    ff_pair,
    forward_event,
    forward_optical_map,
    mink_dot,
    nonabelian_f_expansion_check,
    propagator,
)
from mixing import C, J, M, currents


class GaugeMixingTests(unittest.TestCase):
    def test_ff_pair_matches_section20_currents(self):
        p = np.array([1.0, 0.0, 0.0, 1.0])
        q = np.array([1.0, 0.0, 0.0, -1.0])
        x, y = np.eye(4)[1:3]
        pq = mink_dot(p, q)
        for i, a in enumerate((x, y)):
            for j, b in enumerate((x, y)):
                got = ff_pair(p, a, q, b) / pq
                np.testing.assert_allclose(got, currents(p, q, a, b), atol=1e-14, rtol=0)
                np.testing.assert_allclose(got, J[:, 2 * i + j], atol=1e-14, rtol=0)

    def test_ward_identity_random_su2(self):
        rng = np.random.default_rng(51)
        worst_ward = 0.0
        worst_shift = 0.0
        for _ in range(48):
            energy = rng.uniform(0.3, 2.2)
            theta = rng.uniform(0.2, 2.9)
            p, a, _ = forward_event(energy + 1e-8j, theta)
            a *= rng.normal(size=(4, 1))
            a[:, 2] = rng.normal(size=4)
            c = rng.normal(size=(4, 3))
            for rep in ("singlet", "quintet", "symmetric"):
                ref = amplitude(p, a, c, rep=rep)
                for i in range(4):
                    v = a.copy()
                    v[i] = p[i]
                    worst_ward = max(worst_ward, abs(amplitude(p, v, c, rep=rep)))
                    shifted = a.copy()
                    shifted[i] = a[i] + rng.normal() * p[i]
                    worst_shift = max(worst_shift, abs(amplitude(p, shifted, c, rep=rep) - ref))
            self.assertEqual(nonabelian_f_expansion_check(p, a, c), 0.0)
        print(f"max Ward residual {worst_ward:.3e}, max gauge-shift residual {worst_shift:.3e}")
        self.assertLess(worst_ward, 1e-11)
        self.assertLess(worst_shift, 1e-11)

    def test_full_permutation_and_crossing_symmetry(self):
        p, a, _ = forward_event(1.15 + 1e-8j, 0.85)
        a[:, 2] = [0.2, -0.4, 0.7, 0.3]
        c = np.array([
            [1.0, 0.2, -0.1],
            [0.3, 0.9, 0.4],
            [-0.5, 0.1, 0.8],
            [0.6, -0.7, 0.2],
        ])
        for rep in ("singlet", "quintet", "symmetric"):
            ref = amplitude(p, a, c, rep=rep)
            for perm in permutations(range(4)):
                idx = list(perm)
                self.assertLess(abs(ref - amplitude(p[idx], a[idx], c[idx], rep=rep)), 1e-11)

    def test_forward_optical_identity_above_threshold(self):
        basis = np.eye(4)[[1, 2]]
        for u in (1.04, 1.44, 2.0, 4.0, 8.0):
            energy = np.sqrt(u / 4.0) + 1e-10j
            p, _, c = forward_event(energy, 0.0)
            t = np.array([
                amplitude(p, basis[list(ix)], c, rep="symmetric")
                for ix in product((0, 1), repeat=4)
            ]).reshape(4, 4)
            # In all-incoming convention, T_fwd(u + i0) has cut (T - T^dag)/i = V^dag V >= 0.
            cut = (t - t.conj().T) / 1j
            v = forward_optical_map(u)
            np.testing.assert_allclose(cut, v.conj().T @ v, atol=1e-8, rtol=1e-7)
            eigs = np.linalg.eigvalsh(cut)
            self.assertGreaterEqual(eigs.min(), -1e-9)
            self.assertEqual(np.linalg.matrix_rank(cut, tol=1e-8), 2)

    def test_same_color_singlet_optical_identity(self):
        basis = np.eye(4)[[1, 2]]
        for u in (1.44, 3.0, 6.0):
            energy = np.sqrt(u / 4.0) + 1e-10j
            p, _, _ = forward_event(energy, 0.0)
            c = np.tile(np.array([1.0, 0.0, 0.0]), (4, 1))
            t = np.array([
                amplitude(p, basis[list(ix)], c, rep="singlet")
                for ix in product((0, 1), repeat=4)
            ]).reshape(4, 4)
            cut = (t - t.conj().T) / 1j
            # Color factor = 1 instead of 1/2 -> scale V by sqrt(2).
            v = np.sqrt(2.0) * forward_optical_map(u)
            np.testing.assert_allclose(cut, v.conj().T @ v, atol=1e-8, rtol=1e-7)
            self.assertGreaterEqual(np.linalg.eigvalsh(cut).min(), -1e-9)

    def test_section18_threshold_obstruction_vs_mixing(self):
        ratios = []
        for u in (1.0001, 1.001, 1.01, 1.02, 1.05, 1.2, 1.44, 2.0, 4.0, 8.0):
            alpha_c = critical_mixing_strength(u)
            ratios.append((u, alpha_c, alpha_c * (u - 1.0)))
            if u != 4.0:
                self.assertGreater(alpha_c, 0.0)
                below = combined_forward_cut(u, alpha_mix=0.95 * alpha_c)
                above = combined_forward_cut(u, alpha_mix=1.05 * alpha_c)
                self.assertLess(np.linalg.eigvalsh(below).min(), -1e-10)
                self.assertGreaterEqual(np.linalg.eigvalsh(above).min(), -1e-10)
            else:
                # At u = 4, H_19 has A = 0 and -B ww^T < 0, still positive alpha_c needed.
                self.assertGreater(alpha_c, 0.0)
        # Exact analytic threshold limit via the Schur complement of (CC^T)^{-1}
        # in the orthonormal (d^, w^) basis:
        #   -H_19 ~ (2/k) w^ w^T,   H_mix ~ (k/4) (CC^T)^{-1}
        # so lim_{u->1+} (u - 1) * alpha_crit(u) = 8 * (CC^T)_{22}.
        exact_limit = 8.0 * float((C @ C.T)[1, 1])
        print("u, alpha_crit, alpha_crit*(u-1):")
        for u, a, prod in ratios:
            print(f"  u={u:5.3f}  alpha_crit={a:10.4f}  alpha_crit*(u-1)={prod:8.4f}")
        print(f"analytic threshold limit 8*(CC^T)_22 = {exact_limit:.4f}")
        self.assertAlmostEqual(ratios[0][2], exact_limit, places=1)
        # Near threshold u -> 1+, alpha_crit diverges ~ 1/(u-1).
        self.assertGreater(ratios[0][1], 500.0 * ratios[5][1])

    def test_subthreshold_gap_poles(self):
        # Negative real axis has no poles: R(z) is positive definite for z <= 0.
        for z in (-10.0, -2.0, -0.5, 0.0):
            r = propagator(z)
            np.testing.assert_allclose(r, r.T, atol=1e-14)
            self.assertGreater(np.linalg.eigvalsh(r).min(), 0.0)
        # Bracket the two known simple poles z1 ~ 0.860391, z2 ~ 0.961759.
        for lo, hi in ((0.85, 0.87), (0.95, 0.97)):
            d_lo = np.linalg.det(np.linalg.inv(propagator(lo)))
            d_hi = np.linalg.det(np.linalg.inv(propagator(hi)))
            self.assertLess(d_lo * d_hi, 0.0)

    def test_adjoint_i1_ward_crossing_and_optical(self):
        rng = np.random.default_rng(101)
        worst_ward = 0.0
        for _ in range(24):
            p, a, _ = forward_event(rng.uniform(0.3, 1.8) + 1e-8j, rng.uniform(0.2, 2.8))
            a *= rng.normal(size=(4, 1))
            a[:, 2] = rng.normal(size=4)
            c = rng.normal(size=(4, 3))
            for i in range(4):
                v = a.copy()
                v[i] = p[i]
                worst_ward = max(worst_ward, abs(adjoint_amplitude(p, v, c)))
        print(f"adjoint I=1 max Ward residual {worst_ward:.3e}")
        self.assertLess(worst_ward, 1e-11)

        # Full 24-permutation Bose/crossing symmetry.
        p, a, _ = forward_event(1.1 + 1e-8j, 0.7)
        a[:, 2] = [0.2, -0.3, 0.5, 0.8]
        c = np.array([[1.0, 0.1, 0.2], [0.2, 0.9, -0.1], [-0.3, 0.2, 0.7], [0.4, -0.5, 0.3]])
        ref = adjoint_amplitude(p, a, c)
        for perm in permutations(range(4)):
            idx = list(perm)
            self.assertLess(abs(ref - adjoint_amplitude(p[idx], a[idx], c[idx])), 1e-11)

        # Forward block at u = 1.44: exact Lorentz/Krein opposite-sign theorem!
        # For the adjoint (I=1) 2-form B = f1 f2 - f2 f1:
        #   - symmetric polarization d = (1,0,0,1) produces a purely ELECTRIC 2-form B_{03}
        #     with negative Minkowski norm <B,B> < 0;
        #   - antisymmetric polarization w = (0,1,-1,0) produces a purely MAGNETIC 2-form B_{12}
        #     with positive Minkowski norm <B,B> > 0.
        # Because <Bd,Bd> = -<B,B>, the absorptive eigenvalues are strictly opposite in sign!
        basis = np.eye(4)[[1, 2]]
        u = 1.44
        p, _, c = forward_event(np.sqrt(u / 4.0) + 1e-10j, 0.0)
        t = np.array([
            adjoint_amplitude(p, basis[list(ix)], c)
            for ix in product((0, 1), repeat=4)
        ]).reshape(4, 4)
        cut = (t - t.conj().T) / 1j
        eigs = np.linalg.eigvalsh(cut)
        self.assertLess(eigs.min(), -1.0)
        self.assertGreater(eigs.max(), 1.0)
        self.assertAlmostEqual(float(eigs.min() + eigs.max()), 0.0, places=9)
        self.assertAlmostEqual(float(np.linalg.eigvalsh(cut)[1]), 0.0, places=9)
        self.assertAlmostEqual(float(np.linalg.eigvalsh(cut)[2]), 0.0, places=9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
