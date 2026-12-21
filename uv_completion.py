"""UCSH 5.5: Soft causal UV form factor eliminating Lee-Wick poles.

Replaces the local dim-6/8 gluon spectral density rho_YM * s^2 / 4 (which produced
physical-sheet Lee-Wick poles at |z_LW| ~ 114 in UCSH 5.4) with the UV-softened
positive spectral density

    rho_g(s) = (rho_YM / 4) * s^2 / (1 + s / L)^2,    L = Lambda_UV^2 > 0.

Its exact once-subtracted dispersion integral is closed-form analytic on C \ [0, inf):

    Sigma_g(z) = (rho_YM * L^2 / (4 pi)) * z * [ z/(z+L)^2 * ln(L/(-z)) + 1/(z+L) ].

Because rho_g(s) >= 0 and rho_g(s) -> const as s -> inf, Sigma_g(z) is a genuine
Herglotz/Nevanlinna function (Im Sigma_g(z) > 0 for all Im(z) > 0) with sublinear
UV growth O(ln|z|). Consequently the full dressed propagator

    R_uv(z) = [M - z I_2 - CC^T/sqrt(1-z) - Sigma_g(z) I_2]^{-1}

simultaneously satisfies:
  1. Exact Schwarz reflection R_uv(conj(z)) = R_uv(z)^dag.
  2. Exact on-shell cut Im Sigma_g(u+i0) = rho_g(u) and 4x4 S-matrix unitarity.
  3. Strict Herglotz bound Im D_uv(z) < -Im(z) I_2 < 0 on all of Im(z) > 0.
  4. Zero Lee-Wick poles, zero negative-real tachyons, zero physical-sheet ghosts.
"""
import numpy as np
from mixing import C, M
from multichannel_smatrix import RHO_YM


def rho_gluon_soft(s, uv_scale=10.0, phase_space=RHO_YM):
    """UV-softened positive gluon spectral density rho_g(s)."""
    s = np.asarray(s, dtype=float)
    return 0.25 * phase_space * (s ** 2) / (1.0 + s / uv_scale) ** 2


def sigma_gluon_soft(z, uv_scale=10.0, phase_space=RHO_YM):
    """Closed-form analytic subtracted gluon self-energy Sigma_g(z).

    Regularized analytically at the removable point z = -uv_scale where
    the bracket equals 1 / (2 * uv_scale).
    """
    z = complex(z)
    L = float(uv_scale)
    pref = phase_space * (L ** 2) / (4.0 * np.pi)
    if z == 0.0:
        return 0.0j
    eps = z + L
    if abs(eps) < 1e-4 * L:
        # Taylor series around z = -L: 1/(2L) - eps/(6L^2) + eps^2/(12L^3) - eps^3/(20L^4)
        bracket = (
            1.0 / (2.0 * L)
            - eps / (6.0 * L ** 2)
            + eps ** 2 / (12.0 * L ** 3)
            - eps ** 3 / (20.0 * L ** 4)
        )
    else:
        bracket = (z / (eps ** 2)) * np.log(L / (-z)) + 1.0 / eps
    return pref * z * bracket


def uv_complete_inverse(z, uv_scale=10.0, mass=M, coupling=C, phase_space=RHO_YM):
    """Inverse propagator D_uv(z) = M - zI - CC^T/sqrt(1-z) - Sigma_g(z) I."""
    z = complex(z)
    self_c = (coupling @ coupling.T) / np.sqrt(1.0 - z)
    self_g = sigma_gluon_soft(z, uv_scale=uv_scale, phase_space=phase_space) * np.eye(2)
    return mass - z * np.eye(2) - self_c - self_g


def uv_complete_propagator(z, uv_scale=10.0, mass=M, coupling=C, phase_space=RHO_YM):
    return np.linalg.inv(uv_complete_inverse(z, uv_scale=uv_scale, mass=mass,
                                             coupling=coupling, phase_space=phase_space))


def uv_complete_s_matrix(u, uv_scale=10.0, mass=M, coupling=C, phase_space=RHO_YM):
    """Exact unitary S-matrix: 2x2 elastic (0<u<1), 4x4 inelastic (u>1)."""
    if u <= 0.0 or u == 1.0:
        raise ValueError("require u > 0 and u != 1")
    wg = np.sqrt(2.0 * rho_gluon_soft(u, uv_scale=uv_scale, phase_space=phase_space)) * np.eye(2, dtype=complex)
    if u < 1.0:
        w = wg
    else:
        wc = np.sqrt(2.0 / np.sqrt(u - 1.0)) * coupling.T.astype(complex)
        w = np.vstack([wg, wc])
    r = uv_complete_propagator(u + 1e-12j, uv_scale=uv_scale, mass=mass,
                               coupling=coupling, phase_space=phase_space)
    return np.eye(w.shape[0], dtype=complex) + 1j * (w @ r @ w.conj().T)
