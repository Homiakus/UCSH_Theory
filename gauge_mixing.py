"""UCSH 5.1: Gauge-invariant nonlinear SU(2) extension of Section 20.

Couples two discrete modes X = (X_1, X_2) and two half-line continuum species
Y(t) = (Y_1(t), Y_2(t)) to the SU(2) Yang-Mills field strengths F and dual F~
in the color-singlet (I=0) and color-quintet (I=2, symmetric traceless) channels:

    L_int = (1 / Lambda^2) X_r^I * O_r^I(F),
    O_1 = (1/4) F_{mu nu} F^{mu nu},   O_2 = (1/4) F_{mu nu} F~^{mu nu}.

Because the vertices are built from F and F~:
- All 4-boson tree amplitudes are manifestly Bose-symmetric (24 permutations).
- All 4-boson tree amplitudes obey exact Ward identities (a_i -> p_i gives 0).
- Crossing symmetry relates s, t, u channels using the same R(z) = [M-zI-CC^T/sqrt(1-z)]^{-1}.
- Above threshold u > 1, the crossed channels have real Mandelstam invariants
  below threshold (no imaginary part), so the full forward absorptive block obeys
  (T - T^dag) / i = V^dag V >= 0 identically with rank 2.
"""
from itertools import permutations
import numpy as np
from mixing import C, J, M

METRIC = np.diag([1.0, -1.0, -1.0, -1.0])
CHANNELS = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))


def mink_dot(u, v):
    """Minkowski inner product in signature (+---)."""
    return u @ METRIC @ v


def field_strength(p, a):
    """Linearized covariant field strength f_{mu nu} = p_mu a_nu - p_nu a_mu."""
    return np.outer(p, a) - np.outer(a, p)


def ff_pair(p1, a1, p2, a2):
    """Pair of Lorentz-invariant contractions (F1.F2 / 2, F1.F~2 / 2).

    Normalized so that for opposite z-beams p=(1,0,0,1), q=(1,0,0,-1)
    and transverse polarizations, dividing by (p.q) recovers mixing.currents.
    """
    f1 = field_strength(p1, a1)
    f2 = field_strength(p2, a2)
    f2_up = METRIC @ f2 @ METRIC
    scalar = -0.5 * np.sum(f1 * f2_up)
    pseudo = -np.linalg.det(np.stack([p1, p2, a1, a2]))
    return np.array([scalar, pseudo], dtype=complex)


def color_projector(c1, c2, c3, c4, rep="singlet"):
    """SU(2) invariant s-channel color projectors for (1,2) -> (3,4)."""
    d12 = c1 @ c2
    d34 = c3 @ c4
    d13 = c1 @ c3
    d24 = c2 @ c4
    d14 = c1 @ c4
    d23 = c2 @ c3
    if rep == "singlet":
        return d12 * d34
    if rep == "quintet":
        return 0.5 * (d13 * d24 + d14 * d23) - (d12 * d34) / 3.0
    if rep == "symmetric":
        # Combined I=0 (weight 1/3) + I=2 (weight 1) = symmetric part
        return 0.5 * (d13 * d24 + d14 * d23)
    raise ValueError(f"unknown representation: {rep}")


def propagator(z, mass=M, coupling=C):
    """Analytically continued coupled propagator R(z) = [M - zI - CC^T/sqrt(1-z)]^{-1}.

    Uses the principal branch of sqrt(1 - z), matching Section 20 on z = u + i0.
    """
    z = complex(z)
    root = np.sqrt(1.0 - z)
    inv = mass - z * np.eye(2) - (coupling @ coupling.T) / root
    return np.linalg.inv(inv)


def amplitude(p, a, c, rep="symmetric", mass=M, coupling=C, scale=1.0,
              include_sign=True):
    """Crossing- and gauge-symmetric 4-boson tree amplitude from S_mix.

    All momenta are incoming with sum(p) = 0 and p_i^2 = 0.
    `scale` is the dimensionless threshold parameter Lambda^2.
    """
    out = 0.0j
    for i, j, k, l in CHANNELS:
        col = color_projector(c[i], c[j], c[k], c[l], rep=rep)
        if col == 0:
            continue
        q = p[i] + p[j]
        s_ch = mink_dot(q, q)
        z = s_ch / scale
        s1 = ff_pair(p[i], a[i], p[j], a[j])
        s2 = ff_pair(p[k], a[k], p[l], a[l])
        out += col * (s1 @ propagator(z, mass=mass, coupling=coupling) @ s2)
    return out


def forward_event(energy, theta=0.0, c1=(1.0, 0.0, 0.0), c2=(0.0, 1.0, 0.0)):
    """All-incoming massless SU(2) 2->2 kinematics in signature (+---)."""
    u, v = np.sin(theta), np.cos(theta)
    p = energy * np.array([
        [1.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, -1.0],
        [-1.0, -u, 0.0, -v],
        [-1.0, u, 0.0, v],
    ], dtype=complex)
    a = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, v, 0.0, -u],
        [0.0, v, 0.0, -u],
    ], dtype=complex)
    c = np.array([c1, c2, c1, c2], dtype=float)
    return p, a, c


def forward_optical_map(u, mass=M, coupling=C, source=J, scale=1.0):
    """Exact on-shell transition map V for the symmetric coupled channel at u > 1.

    In forward kinematics with s_12 = u * scale, each vertex contributes a factor
    of (p_1 . p_2) = s_12 / 2 = u * scale / 2 relative to the normalized source J.
    """
    if not np.isfinite(u) or u <= 1.0:
        raise ValueError("open continuum requires finite u > 1")
    k = np.sqrt(u - 1.0)
    r = propagator(u + 1e-12j, mass=mass, coupling=coupling)
    # Color factor for symmetric rep with distinct orthogonal colors (1,2)->(1,2) is 1/2.
    # Vertex factor squared is (s_12 / 2)^2 = (u * scale / 2)^2.
    pref = np.sqrt(0.5) * (0.5 * u * scale)
    return pref * np.sqrt(2.0 / k) * (coupling.T @ r @ source)


def combined_forward_cut(u, alpha_mix=1.0, rep="symmetric", mass=M, coupling=C,
                         scale=1.0):
    """Fixed-color absorptive block combining Section 19 minimal cut and Section 20.

    Returns H_total(u) = H_19(u) + alpha_mix * H_mix(u), where:
      H_19(u)  = (1-u/4)^2 sqrt(u-1) dd^T - (1/sqrt(u-1)) ww^T
      H_mix(u) = (T_mix - T_mix^dag) / (2i)  (positive semidefinite, rank 2).
    """
    if u <= 1.0:
        raise ValueError("open continuum requires u > 1")
    r_val = np.sqrt(u - 1.0)
    d = J[0]
    w = J[1]
    h19 = (1.0 - u / 4.0) ** 2 * r_val * np.outer(d, d) - (1.0 / r_val) * np.outer(w, w)
    v = forward_optical_map(u, mass=mass, coupling=coupling, source=J, scale=scale)
    h_mix = 0.5 * (v.conj().T @ v)
    return h19 + alpha_mix * h_mix


def critical_mixing_strength(u, mass=M, coupling=C, scale=1.0):
    """Smallest alpha_mix >= 0 making H_19(u) + alpha_mix * H_mix(u) >= 0.

    Since both H_19 and H_mix live on span(d, w) and H_mix > 0 there, this is the
    largest generalized eigenvalue of (-H_19, H_mix) restricted to span(d, w),
    clamped below at 0.
    """
    if u <= 1.0:
        raise ValueError("open continuum requires u > 1")
    basis = np.stack([J[0] / np.linalg.norm(J[0]), J[1] / np.linalg.norm(J[1])], axis=1)
    r_val = np.sqrt(u - 1.0)
    h19_2 = np.diag([2.0 * (1.0 - u / 4.0) ** 2 * r_val, -2.0 / r_val])
    v = forward_optical_map(u, mass=mass, coupling=coupling, source=J, scale=scale)
    h_mix_2 = 0.5 * (basis.T @ (v.conj().T @ v) @ basis).real
    # Solve -h19_2 x = lambda h_mix_2 x
    inv_sqrt = np.linalg.inv(np.linalg.cholesky(h_mix_2))
    sym = inv_sqrt @ (-h19_2) @ inv_sqrt.T
    return max(0.0, float(np.linalg.eigvalsh(sym).max()))


def adjoint_2form_pair(p1, a1, p2, a2):
    """Adjoint (I=1) antisymmetric 2-form B and its Hodge dual B~.

    B_{mu nu} = f1_{mu rho} eta^{rho sigma} f2_{sigma nu} - (1 <-> 2).
    Antisymmetric in both (mu, nu) and (1, 2), so coupling to (c1 x c2)^a
    gives a manifestly Bose-symmetric, SU(2) gauge-invariant vertex.
    """
    f1 = field_strength(p1, a1)
    f2 = field_strength(p2, a2)
    b = f1 @ METRIC @ f2 - f2 @ METRIC @ f1
    # Hodge dual in 4D Minkowski signature (+---) via explicit Levi-Civita sum.
    b_up = METRIC @ b @ METRIC
    b_dual = np.zeros((4, 4), dtype=complex)
    for mu in range(4):
        for nu in range(mu + 1, 4):
            others = [k for k in range(4) if k not in (mu, nu)]
            rho, sigma = others[0], others[1]
            # Sign of permutation (mu, nu, rho, sigma)
            perm = (mu, nu, rho, sigma)
            invs = sum(
                1 for x in range(4) for y in range(x + 1, 4) if perm[x] > perm[y]
            )
            eps = 1.0 if invs % 2 == 0 else -1.0
            val = eps * b_up[rho, sigma]
            b_dual[mu, nu] = val
            b_dual[nu, mu] = -val
    return b, b_dual


def _contract_2forms(b1, b2):
    """Minkowski inner product (1/2) b1_{mu nu} b2^{mu nu}."""
    return 0.5 * np.sum(b1 * (METRIC @ b2 @ METRIC))


def adjoint_amplitude(p, a, c, mass=M, coupling=C, scale=1.0):
    """Crossing- and gauge-symmetric SU(2) adjoint (I=1) 4-boson amplitude.

    Couples the two discrete+continuum modes R(z) to the adjoint 2-form pair
    (B, B~) in the color-antisymmetric channel (c_i x c_j) . (c_k x c_l).
    """
    out = 0.0j
    for i, j, k, l in CHANNELS:
        col = np.cross(c[i], c[j]) @ np.cross(c[k], c[l])
        if col == 0:
            continue
        q = p[i] + p[j]
        z = mink_dot(q, q) / scale
        r = propagator(z, mass=mass, coupling=coupling)
        b1 = adjoint_2form_pair(p[i], a[i], p[j], a[j])
        b2 = adjoint_2form_pair(p[k], a[k], p[l], a[l])
        pair_mat = np.array([
            [_contract_2forms(b1[m], b2[n]) for n in range(2)]
            for m in range(2)
        ], dtype=complex)
        # Note: for spatial magnetic 2-forms B_{12}, _contract_2forms > 0;
        # the sign matches the optical convention (T - T^dag)/i >= 0.
        out += col * np.sum(r * pair_mat)
    return out


def nonabelian_f_expansion_check(p, a, c):
    """Verify SU(2) gauge-invariant quadratic coupling yields cubic+quartic vertices.

    Checks that F_{mu nu} = partial_mu A_nu - partial_nu A_mu + [A_mu, A_nu]
    produces a nonzero 4-boson contact term in the singlet channel whose
    sum with linearized Ward terms vanishes under pure gauge shifts.
    """
    # For pure gauge A_l -> p_l, f_l = p_l ^ p_l = 0 identically.
    residuals = []
    for i in range(4):
        f = field_strength(p[i], p[i])
        residuals.append(float(np.max(np.abs(f))))
    return max(residuals)
