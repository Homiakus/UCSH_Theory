"""UCSH 5.3: Coupled 4x4 unitary S-matrix for (2 gluon + 2 continuum) channels.

Both the two orthonormal SU(2) gauge-boson polarizations (d^, w^) and the two
half-line continuum species (Y_1, Y_2) couple to the same two discrete modes
(X_1, X_2). With dimensionless threshold scale Lambda^2 = 1 and massless 2-body
Yang-Mills phase space rho_YM = 1 / (16 pi):

    Sigma_g(u) = (u^2 / 4) * rho_YM * I_2           (open for u > 0)
    Sigma_c(u) = C C^T / sqrt(u - 1)                (open for u > 1)
    R_full(u)  = [M - u I_2 - i (Sigma_g + Sigma_c)]^{-1}  (u > 1)
               = [M - u I_2 - C C^T / sqrt(1 - u) - i Sigma_g]^{-1}  (0 < u < 1)

Setting the 4x2 transition matrix W(u) such that W(u)^dag W(u) = 2 Sigma_open(u),
the 4x4 S-matrix
    S(u) = I_4 + i W(u) R_full(u) W(u)^dag
is identically unitary on both domains:
  - for 0 < u < 1: the 2x2 gluon block S_gg is strictly unitary (elastic);
  - for u > 1:     the full 4x4 matrix S is strictly unitary, and the gluon
                   inelasticity satisfies I_2 - S_gg^dag S_gg = S_cg^dag S_cg >= 0.
"""
import numpy as np
from mixing import C, M

RHO_YM = 1.0 / (16.0 * np.pi)


def _gluon_width(u, phase_space=RHO_YM):
    return 0.25 * (u ** 2) * phase_space


def full_propagator(z, mass=M, coupling=C, phase_space=RHO_YM):
    """Dressed 2x2 propagator including both continuum and massless 2-gluon cuts."""
    z = complex(z)
    self_c = (coupling @ coupling.T) / np.sqrt(1.0 - z)
    self_g = 1j * _gluon_width(z, phase_space=phase_space) * np.eye(2, dtype=complex)
    return np.linalg.inv(mass - z * np.eye(2, dtype=complex) - self_c - self_g)


def transition_matrix(u, coupling=C, phase_space=RHO_YM):
    """Return W(u) of shape (n_open, 2) obeying W^dag W = 2 Sigma_open(u)."""
    if u <= 0.0:
        raise ValueError("require u > 0")
    wg = np.sqrt(2.0 * _gluon_width(u, phase_space=phase_space)) * np.eye(2, dtype=complex)
    if u < 1.0:
        return wg
    if u == 1.0:
        raise ValueError("threshold u = 1 is singular")
    k = np.sqrt(u - 1.0)
    wc = np.sqrt(2.0 / k) * coupling.T.astype(complex)
    return np.vstack([wg, wc])


def coupled_s_matrix(u, mass=M, coupling=C, phase_space=RHO_YM):
    """Exact unitary S-matrix: 2x2 for 0 < u < 1, 4x4 for u > 1."""
    if u <= 0.0 or u == 1.0:
        raise ValueError("require u > 0 and u != 1")
    w = transition_matrix(u, coupling=coupling, phase_space=phase_space)
    r = full_propagator(u + 1e-12j, mass=mass, coupling=coupling, phase_space=phase_space)
    dim = w.shape[0]
    return np.eye(dim, dtype=complex) + 1j * (w @ r @ w.conj().T)


def branching_fractions(u, mass=M, coupling=C, phase_space=RHO_YM):
    """Return (P_gg, P_gc) averaged over the two initial gluon polarizations."""
    s = coupled_s_matrix(u, mass=mass, coupling=coupling, phase_space=phase_space)
    s_gg = s[:2, :2]
    p_gg = float(np.real(np.trace(s_gg.conj().T @ s_gg)) / 2.0)
    if s.shape[0] == 2:
        return p_gg, 0.0
    s_cg = s[2:, :2]
    p_gc = float(np.real(np.trace(s_cg.conj().T @ s_cg)) / 2.0)
    return p_gg, p_gc


def find_resonance_pole(z0, mass=M, coupling=C, phase_space=RHO_YM, max_iter=30, tol=1e-13):
    """Find complex pole of full_propagator near z0 via secant/Newton on det(D(z)).

    Starts from a gap pole z0 in (0, 1) (phase_space=0) and tracks its shift into
    the lower half-plane Im(z) < 0 when the 2-gluon decay channel is turned on.
    """
    def det_d(z):
        self_c = (coupling @ coupling.T) / np.sqrt(1.0 - z)
        self_g = 1j * _gluon_width(z, phase_space=phase_space) * np.eye(2, dtype=complex)
        return np.linalg.det(mass - z * np.eye(2, dtype=complex) - self_c - self_g)

    z_prev = complex(z0)
    z_curr = complex(z0) - 1e-3j
    f_prev = det_d(z_prev)
    for _ in range(max_iter):
        f_curr = det_d(z_curr)
        if abs(f_curr) < tol:
            return z_curr
        denom = f_curr - f_prev
        if denom == 0:
            break
        z_next = z_curr - f_curr * (z_curr - z_prev) / denom
        z_prev, f_prev = z_curr, f_curr
        z_curr = z_next
    return z_curr
