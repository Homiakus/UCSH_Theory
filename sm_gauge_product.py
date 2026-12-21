"""UCSH 5.7: Standard Model gauge product SU(3)_c x SU(2)_L x U(1)_Y coupling.

Couples the ghost-free Herglotz propagator R_uv(z) from UCSH 5.5 simultaneously
to the three gauge-singlet pairs of the Standard Model:

    G_1 = (1/4) G_{mu nu}^a G^{a,mu nu},    G_2 = (1/4) G_{mu nu}^a G~^{a,mu nu},
    W_1 = (1/4) W_{mu nu}^i W^{i,mu nu},    W_2 = (1/4) W_{mu nu}^i W~^{i,mu nu},
    B_1 = (1/4) B_{mu nu}   B^{mu nu},      B_2 = (1/4) B_{mu nu}   B~^{mu nu},

with dimensionless coupling vector g = (g_s, g_W, g_B).

Key verified properties:
  1. Electroweak rotation (W^3, B) -> (Z, gamma) by Weinberg angle theta_W:
     photon-Z mixing vanishes identically when g_W = g_B, and is proportional
     to (g_W - g_B) sin(theta_W) cos(theta_W) otherwise.
  2. Cross-channel amplitudes such as gg -> gamma gamma, gg -> ZZ and
     gamma gamma -> ZZ obey exact Ward identities (a_i -> p_i gives 0) and
     Bose symmetry under exchanging initial or final legs.
  3. Above threshold u > 1, the full 3x3 (gauge group) x 2 (parity) forward
     absorptive matrix is strictly positive semidefinite of rank 2 (inherited
     from R_uv(z) and the outer-product coupling structure).
  4. All perturbative Standard Model gauge/gravitational anomalies cancel
     identically per generation, with an even number of SU(2)_L doublets
     (Witten anomaly cancellation: 4 doublets/gen, 12 for 3 generations).
"""
import numpy as np
from gauge_mixing import ff_pair, mink_dot
from uv_completion import rho_gluon_soft, uv_complete_propagator

# Standard Model hypercharges Y (Q = T3 + Y) for one generation including nu_R:
# (name, color_dim, weak_dim, Y, chirality)
SM_ONE_GEN = (
    ("Q_L",  3, 2,  1.0 / 6.0, +1),
    ("u_R",  3, 1,  2.0 / 3.0, -1),
    ("d_R",  3, 1, -1.0 / 3.0, -1),
    ("L_L",  1, 2, -1.0 / 2.0, +1),
    ("e_R",  1, 1, -1.0,       -1),
    ("nu_R", 1, 1,  0.0,       -1),
)


def electroweak_couplings(g_w, g_b, sin2_tw=0.2312):
    """Rotate (g_W, g_B) into the (Z, gamma) basis: returns 2x2 matrix [[c_ZZ, c_Zgamma],[c_Zgamma, c_gg]]."""
    s2 = float(sin2_tw)
    c2 = 1.0 - s2
    sc = np.sqrt(s2 * c2)
    rot = np.array([[np.sqrt(c2), -np.sqrt(s2)], [np.sqrt(s2), np.sqrt(c2)]])
    return rot @ np.diag([g_w, g_b]) @ rot.T


def cross_channel_amplitude(p, a, g_in, g_out, uv_scale=10.0, scale=1.0):
    """s-channel mediated cross-group amplitude (e.g., gg -> gamma gamma or gg -> ZZ)."""
    z = mink_dot(p[0] + p[1], p[0] + p[1]) / scale
    r = uv_complete_propagator(z, uv_scale=uv_scale)
    s1 = ff_pair(p[0], a[0], p[1], a[1])
    s2 = ff_pair(p[2], a[2], p[3], a[3])
    return g_in * g_out * (s1 @ r @ s2)


def gauge_group_cut_block(u, couplings=(1.2, 0.65, 0.35), uv_scale=10.0):
    """Return the 6x6 (3 gauge groups x 2 parities) absorptive matrix at u > 1."""
    if u <= 1.0:
        raise ValueError("open continuum requires u > 1")
    r = uv_complete_propagator(u + 1e-12j, uv_scale=uv_scale)
    im_r = (r - r.conj().T) / (2j)
    # Vertex factor squared (u/2)^2 times outer product g g^T across (SU(3), SU(2), U(1)).
    g = np.asarray(couplings, dtype=float)
    gg = np.outer(g, g)
    return 0.25 * (u ** 2) * np.kron(gg, im_r)


def sm_anomalies(n_gen=3):
    """Compute exact perturbative + Witten SU(2) anomalies for n_gen generations."""
    su3_3 = 0.0
    su3_2_u1 = 0.0
    su2_2_u1 = 0.0
    u1_3 = 0.0
    grav_2_u1 = 0.0
    n_doublets = 0
    for _, dim3, dim2, y, chi in SM_ONE_GEN:
        if dim3 == 3:
            su3_3 += chi * dim2 * 1.0
            su3_2_u1 += chi * dim2 * 0.5 * y
        if dim2 == 2:
            su2_2_u1 += chi * dim3 * 0.5 * y
            n_doublets += dim3
        u1_3 += chi * dim3 * dim2 * (y ** 3)
        grav_2_u1 += chi * dim3 * dim2 * y
    return {
        "SU3^3": n_gen * su3_3,
        "SU3^2_U1": n_gen * su3_2_u1,
        "SU2^2_U1": n_gen * su2_2_u1,
        "U1^3": n_gen * u1_3,
        "grav^2_U1": n_gen * grav_2_u1,
        "SU2_doublets": n_gen * n_doublets,
    }
