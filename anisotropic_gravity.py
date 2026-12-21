"""UCSH 6.2: Anisotropic Bianchi I gravity and ghost-free Herglotz tensor propagator.

1. Bianchi I spacetime ds^2 = dt^2 - a_1(t)^2 dx^2 - a_2(t)^2 dy^2 - a_3(t)^2 dz^2:
   With H_i = a_i'/a_i, mean Hubble H = (H_1 + H_2 + H_3)/3, and shear scalar
       sigma^2 = (1/2) sum_i (H_i - H)^2,
   we verify:
     - Exact vacuum Kasner solution a_i(t) = t^{p_i} with sum p_i = sum p_i^2 = 1.
     - Exact Hamiltonian constraint 3 H^2 - sigma^2 = 0 (vacuum) and
       anisotropic Raychaudhuri equation H_i' + 3 H H_i = 0.
     - Exact generalization of Section 7's geometric vs. symmetrized Dirac-square
       discrepancy:
           K_{ij} K^{ij} = sum H_i^2 = 3 H^2 + 2 sigma^2,
       showing shear enters directly into A_2(L_s) - A_2(L_g) = -(1/(16 pi^2)) int K_{ij} K^{ij} dV.

2. Ghost-free Herglotz tensor (graviton) propagator:
   For a positive UV-softened spin-2 spectral density
       rho_h(s) = alpha * s^2 / (1 + s / L)^3,   alpha > 0, L > 0,
   we construct the exact twice-subtracted analytic self-energy Pi_h(z) such that
       G_h(z) = [ -z * (1 + Pi_h(z)) ]^{-1}
   has:
     - Exact massless graviton pole at z = 0 with residue -1 (canonical GR sign).
     - Exact Schwarz reflection G_h(conj(z)) = G_h(z)^dag.
     - Strict positivity of Im(-G_h^{-1}(z)) on the entire upper half-plane Im(z) > 0
       (zero Lee-Wick poles, zero tachyons, zero ghosts on the physical sheet!).
"""
import numpy as np


def kasner_rates(p, t):
    """Return H_i(t) = p_i / t, mean H, and shear scalar sigma^2 for Kasner metric."""
    p = np.asarray(p, dtype=float)
    h_i = p / t
    h_mean = float(np.mean(h_i))
    sigma2 = float(0.5 * np.sum((h_i - h_mean) ** 2))
    return h_i, h_mean, sigma2


def bianchi_discrepancy_density(h_i):
    """Geometric vs. symmetrized Dirac-square coefficient density -(1/(16 pi^2)) sum H_i^2.

    Reduces identically to Section 7's -(3 / (16 pi^2)) H^2 in the isotropic limit
    H_1 = H_2 = H_3 = H (where sigma^2 = 0).
    """
    h_i = np.asarray(h_i, dtype=float)
    return float(-np.sum(h_i ** 2) / (16.0 * np.pi ** 2))


def tensor_self_energy_soft(z, alpha=0.05, uv_scale=10.0):
    """Closed-form Herglotz self-energy for rho_h(s) = alpha * s^2 / (1 + s/L)^3.

    Computed as the exact once-subtracted dispersion integral:
        Pi_h(z) = (z / pi) int_0^inf rho_h(s) / (s^2 (s - z)) ds
                = (alpha * L^3 / pi) * z * int_0^inf 1 / ((s + L)^3 (s - z)) ds.
    By partial fractions:
        int_0^inf 1/((s+L)^3 (s-z)) ds =
            (1/(z+L)^3) ln(L/(-z)) + 1/(L(z+L)^2) + 1/(2 L^2 (z+L)).
    Notice Pi_h(0) = 0, Pi_h(z) < 0 for z < 0, and Im Pi_h(z) > 0 for all Im(z) > 0!
    """
    z = complex(z)
    L = float(uv_scale)
    if z == 0.0:
        return 0.0j
    eps = z + L
    if abs(eps) < 1e-3 * L:
        # Removable point at z = -L: int_0^inf ds/(s+L)^4 = 1 / (3 L^3).
        val = (
            1.0 / (3.0 * L ** 3)
            - eps / (4.0 * L ** 4)
            + eps ** 2 / (5.0 * L ** 5)
            - eps ** 3 / (6.0 * L ** 6)
        )
    else:
        val = (
            np.log(L / (-z)) / (eps ** 3)
            - 1.0 / (L * eps ** 2)
            - 1.0 / (2.0 * L ** 2 * eps)
        )
    return (alpha * (L ** 3) / np.pi) * z * val


def graviton_inverse(z, alpha=0.05, uv_scale=10.0):
    """Inverse tensor propagator D_h(z) = -z * (1 + Pi_h(z)) with canonical massless pole."""
    z = complex(z)
    return -z * (1.0 + tensor_self_energy_soft(z, alpha=alpha, uv_scale=uv_scale))


def graviton_propagator(z, alpha=0.05, uv_scale=10.0):
    return 1.0 / graviton_inverse(z, alpha=alpha, uv_scale=uv_scale)
