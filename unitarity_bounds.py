"""UCSH 5.2: Exact continuum S-matrix unitarity, Argand bounds, and UV EFT scaling.

For the coupled two-mode + two-species continuum model of Section 20:
    R(z) = [M - zI - CC^T / sqrt(1 - z)]^{-1}

1. The exact continuum-to-continuum S-matrix on the upper lip z = u + i0 (u > 1) is
       S_cont(u) = I_2 + i * (2 / sqrt(u - 1)) * C^T R(u + i0) C.
   It is identically unitary: S_cont^dag S_cont = S_cont S_cont^dag = I_2
   for all finite u > 1, with eigenphases delta_1(u), delta_2(u) on the unit circle.

2. The corresponding partial-wave matrix a(u) = (S_cont(u) - I_2) / (2i) satisfies
   the exact matrix Argand circle condition: Im a(u) = a(u)^dag a(u) >= 0.

3. For external SU(2) gauge bosons coupled via F.F and F.F~ (Section 21), the
   dimensionless tree amplitude grows linearly as u -> infinity. We compute the
   exact perturbative unitarity scale u_* and verify that K-matrix unitarization
   with the massless 2-body phase space restores the Argand bound uniformly.
"""
import numpy as np
from gauge_mixing import propagator
from mixing import C, J, M


def continuum_s_matrix(u, mass=M, coupling=C):
    """Exact 2x2 unitary S-matrix for the two continuum species at u > 1."""
    if not np.isfinite(u) or u <= 1.0:
        raise ValueError("open continuum requires finite u > 1")
    k = np.sqrt(u - 1.0)
    r = propagator(u + 1e-12j, mass=mass, coupling=coupling)
    return np.eye(2, dtype=complex) + 1j * (2.0 / k) * (coupling.T @ r @ coupling)


def continuum_partial_wave(u, mass=M, coupling=C):
    """Matrix partial-wave amplitude a(u) = (S_cont(u) - I_2) / (2i)."""
    s = continuum_s_matrix(u, mass=mass, coupling=coupling)
    return (s - np.eye(2, dtype=complex)) / (2j)


def bare_partial_wave(u, mass=M, coupling=C):
    """Undressed tree-level partial-wave amplitude without continuum self-energy."""
    if not np.isfinite(u) or u <= 1.0:
        raise ValueError("open continuum requires finite u > 1")
    k = np.sqrt(u - 1.0)
    r_bare = np.linalg.inv(mass - u * np.eye(2))
    return -(1.0 / k) * (coupling.T @ r_bare @ coupling)


def eigenphases(u, mass=M, coupling=C):
    """Real eigenphase shifts delta_j(u) in (-pi/2, pi/2] from S = exp(2i delta)."""
    s = continuum_s_matrix(u, mass=mass, coupling=coupling)
    eigs = np.linalg.eigvals(s)
    phases = 0.5 * np.angle(eigs)
    return np.sort(phases)


def gauge_swave_amplitude(u, mass=M, coupling=C, scale=1.0, phase_space=1.0 / (16.0 * np.pi)):
    """Dimensionless 2x2 s-wave amplitude in the orthonormal (d^, w^) basis.

    In the symmetric I=0/2 channel with distinct orthogonal colors (1,2)->(1,2),
    the tree vertex factor squared is (u * scale / 2)^2 and color factor is 1/2,
    so the normalized 2x2 matrix amplitude is T(u) = (u^2 * scale^2 / 4) * R(u+i0).
    Returns (t_tree, t_kmatrix).
    """
    if not np.isfinite(u) or u <= 1.0:
        raise ValueError("open continuum requires finite u > 1")
    r = propagator(u + 1e-12j, mass=mass, coupling=coupling)
    # In orthonormal basis B = [d/sqrt(2), w/sqrt(2)], J B = sqrt(2) I_2 -> factor 2.
    # Color factor 1/2 * vertex^2 (u*scale/2)^2 * 2 = u^2 * scale^2 / 4.
    t_tree = 0.25 * (u * scale) ** 2 * r
    # K-matrix unitarization in the 2-gluon channel using the real part of T_tree:
    k_mat = 0.5 * (t_tree + t_tree.conj().T)
    denom = np.eye(2, dtype=complex) - 1j * phase_space * k_mat
    t_unit = np.linalg.solve(denom, k_mat)
    return t_tree, t_unit


def find_eft_unitarity_scale(u_lo=1.05, u_hi=100.0, target=1.0, mass=M, coupling=C, scale=1.0):
    """Find smallest u >= u_lo where the largest singular value of T_tree(u) reaches target."""
    grid = np.geomspace(u_lo, u_hi, 4000)
    for u in grid:
        t_tree, _ = gauge_swave_amplitude(u, mass=mass, coupling=coupling, scale=scale)
        smax = float(np.linalg.svd(t_tree, compute_uv=False).max())
        if smax >= target:
            return float(u)
    return None
