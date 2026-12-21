"""UCSH 5.4: Kallen-Lehmann spectral representation, causality and ghost checks.

1. Analytic Section 20 propagator R(z) = [M - zI - CC^T/sqrt(1-z)]^{-1}:
   - Exact Schwarz reflection: R(conj(z)) = R(z)^dag.
   - Exact unsubtracted Kallen-Lehmann representation:
         R(z) = sum_{j=1}^2 W_j / (z_j - z) + int_1^inf rho_R(s) / (s - z) ds
     with positive semidefinite weights W_j >= 0 and density
         rho_R(s) = (1/pi) Im R(s + i0) >= 0.
   - Exact canonical sum rule: W_1 + W_2 + int_1^inf rho_R(s) ds = I_2.
   - Zero complex poles on the entire physical sheet C \ [0, inf) via the
     argument principle and the Herglotz/Nevanlinna sign Im(D(z)) < 0 for Im(z) > 0.

2. Causal audit of UCSH 5.3's gluon self-energy:
   - The on-shell K-matrix width -i (z^2/4) rho_YM I_2 violates Schwarz reflection
     off the real cut (exact on-shell unitarity, non-analytic off-shell).
   - Replacing it with the subtracted analytic gluon loop
         Sigma_g(z) = -(rho_YM / (4 pi)) z^2 ln(-z / mu^2)
     restores Schwarz reflection and preserves the exact on-shell cut
         Im Sigma_g(u + i0) = +(rho_YM / 4) u^2  (u > 0),
     hence keeps exact 4x4 S-matrix unitarity while remaining analytic on C \ [0, inf).
   - Because of the z^2 UV growth of the dim-6/8 EFT vertex, we also probe the
     physical sheet for high-energy Landau/Lee-Wick poles.
"""
import mpmath as mp
import numpy as np
from mixing import C, M
from multichannel_smatrix import RHO_YM

_M_MP = mp.matrix([[mp.mpf("2"), mp.mpf("0.3")], [mp.mpf("0.3"), mp.mpf("3")]])
_C_MP = mp.matrix([[mp.mpf("0.6"), mp.mpf("0.2")], [mp.mpf("0.1"), mp.mpf("0.7")]])
_CCT_MP = _C_MP * _C_MP.T


def _inv_d_mp(z):
    d = _M_MP - z * mp.eye(2) - _CCT_MP / mp.sqrt(1 - z)
    return d ** -1


def gap_pole_data_mp(brackets=((mp.mpf("0.85"), mp.mpf("0.87")),
                               (mp.mpf("0.95"), mp.mpf("0.97")))):
    """High-precision subthreshold poles z_j and PSD residue matrices W_j."""
    def det_d(z):
        d = _M_MP - z * mp.eye(2) - _CCT_MP / mp.sqrt(1 - z)
        return d[0, 0] * d[1, 1] - d[0, 1] * d[1, 0]

    poles = []
    weights = []
    for lo, hi in brackets:
        zj = mp.findroot(det_d, (lo, hi), solver="anderson", tol=mp.mpf("1e-30"))
        zj = mp.re(zj)
        d = _M_MP - zj * mp.eye(2) - _CCT_MP / mp.sqrt(1 - zj)
        dp = -mp.eye(2) - _CCT_MP / (2 * (1 - zj) ** mp.mpf("1.5"))
        # Unit null vector of 2x2 real symmetric singular matrix d.
        v = mp.matrix([-d[0, 1], d[0, 0]])
        norm = mp.sqrt(v[0] ** 2 + v[1] ** 2)
        v = v / norm
        denom = -(v.T * dp * v)[0]
        wj = (v * v.T) / denom
        poles.append(zj)
        weights.append(wj)
    return poles, weights


def spectral_density_mp(s):
    """Exact continuum spectral density rho_R(s) = (1/pi) Im R(s + i0) for s > 1."""
    k = mp.sqrt(s - 1)
    # On z = s + i0, -CC^T / sqrt(1 - z) = -i CC^T / k
    d = _M_MP - s * mp.eye(2) - 1j * _CCT_MP / k
    r = d ** -1
    return mp.matrix([[mp.im(r[i, j]) / mp.pi for j in range(2)] for i in range(2)])


def _rho_times_2t_mp(t):
    """Regularized integrand 2 * t * rho_R(1 + t^2), smooth even at t = 0."""
    s = 1 + t * t
    # Multiply (M - s I - i CC^T / t)^{-1} by t -> [t (M - s I) - i CC^T]^{-1}.
    d_reg = t * (_M_MP - s * mp.eye(2)) - 1j * _CCT_MP
    r_reg = d_reg ** -1
    # 2 * t * Im(R) / pi = 2 * t^2 * Im(r_reg) / pi.
    return mp.matrix([[2 * t * t * mp.im(r_reg[i, j]) / mp.pi for j in range(2)] for i in range(2)])


def kallen_lehmann_eval_mp(z, poles=None, weights=None):
    """Evaluate R(z) via sum_j W_j/(z_j - z) + int_1^inf rho_R(s)/(s - z) ds."""
    if poles is None or weights is None:
        poles, weights = gap_pole_data_mp()
    out = mp.zeros(2, 2)
    for zj, wj in zip(poles, weights):
        out += wj / (zj - z)
    # Substitute s = 1 + t^2 to remove the threshold branch singularity.
    for i in range(2):
        for j in range(2):
            def integrand(t, i=i, j=j):
                return _rho_times_2t_mp(t)[i, j] / (1 + t * t - z)
            out[i, j] += mp.quad(integrand, [0, mp.mpf("0.5"), 1, 2, 5, mp.inf])
    return out


def canonical_sum_rule_mp(poles=None, weights=None):
    """Evaluate sum_j W_j + int_1^inf rho_R(s) ds (theoretically equal to I_2)."""
    if poles is None or weights is None:
        poles, weights = gap_pole_data_mp()
    out = mp.zeros(2, 2)
    for wj in weights:
        out += wj
    for i in range(2):
        for j in range(2):
            def integrand(t, i=i, j=j):
                return _rho_times_2t_mp(t)[i, j]
            out[i, j] += mp.quad(integrand, [0, mp.mpf("0.5"), 1, 2, 5, mp.inf])
    return out


def herglotz_margin(z, mass=M, coupling=C):
    """Return max eigenvalue of Im(D(z)) for Im(z) > 0.

    Because Im(D(z)) = -Im(z) * (I + CC^T * factor) is strictly negative definite
    on the entire upper half-plane Im(z) > 0, D(z) can never be singular there.
    """
    z = complex(z)
    d = mass - z * np.eye(2) - (coupling @ coupling.T) / np.sqrt(1.0 - z)
    im_d = (d - d.conj().T) / (2j)
    return float(np.linalg.eigvalsh(im_d).max())


def causal_gluon_propagator(z, mass=M, coupling=C, phase_space=RHO_YM, mu2=1.0):
    """Analytic Schwarz-symmetric propagator with subtracted gluon loop.

    Sigma_g(z) = -(rho_YM / (4 pi)) * z^2 * ln(-z / mu^2), principal branch.
    On z = u + i0 (u > 0): -z = u exp(-i pi) -> ln(-z) = ln(u) - i pi,
    so Im(Sigma_g(u + i0)) = +(rho_YM / 4) * u^2, matching UCSH 5.3 on shell.
    """
    z = complex(z)
    self_c = (coupling @ coupling.T) / np.sqrt(1.0 - z)
    self_g = -(phase_space / (4.0 * np.pi)) * (z ** 2) * np.log(-z / mu2) * np.eye(2)
    return np.linalg.inv(mass - z * np.eye(2) - self_c - self_g)


def causal_gluon_det(z, mass=M, coupling=C, phase_space=RHO_YM, mu2=1.0):
    z = complex(z)
    self_c = (coupling @ coupling.T) / np.sqrt(1.0 - z)
    self_g = -(phase_space / (4.0 * np.pi)) * (z ** 2) * np.log(-z / mu2) * np.eye(2)
    return np.linalg.det(mass - z * np.eye(2) - self_c - self_g)


def find_uv_ghost_pole(z_guess, phase_space=RHO_YM, mu2=1.0, max_iter=50, tol=1e-12):
    """Search for a UV Landau/Lee-Wick pole of the causal z^2 ln(-z) propagator."""
    z_prev = complex(z_guess)
    z_curr = complex(z_guess) * (1.0 + 1e-3j)
    f_prev = causal_gluon_det(z_prev, phase_space=phase_space, mu2=mu2)
    for _ in range(max_iter):
        f_curr = causal_gluon_det(z_curr, phase_space=phase_space, mu2=mu2)
        if abs(f_curr) < tol:
            return z_curr
        denom = f_curr - f_prev
        if denom == 0:
            break
        z_next = z_curr - f_curr * (z_curr - z_prev) / denom
        z_prev, f_prev = z_curr, f_curr
        z_curr = z_next
    return None
