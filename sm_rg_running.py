"""UCSH 5.8: One- and two-loop Standard Model gauge coupling RG evolution.

Addresses Audit item 017 (replacing single-scale 1-loop estimates with explicit
threshold inputs and 2-loop RGEs) in the MS-bar scheme with GUT normalization
g_1 = sqrt(5/3) g':

    d g_i / d t = b_i g_i^3 / (16 pi^2)
                  + g_i^3 / (16 pi^2)^2 * [ sum_j B_{ij} g_j^2 - c_i y_t^2 ]

where t = ln(mu / M_Z) and we include the dominant 1-loop running of y_t.
All PDG inputs at M_Z are explicitly isolated as constants so input
sensitivity and the minimal-SM non-unification gap remain reproducible.
"""
import numpy as np

# Explicit PDG MS-bar inputs at M_Z (GeV).
M_Z = 91.1876
M_PL = 1.2209e19
ALPHA_EM_INV_MZ = 127.951
SIN2_TW_MZ = 0.23122
ALPHA_S_MZ = 0.1179
Y_T_MZ = 0.935  # MS-bar top Yukawa at M_Z

# Exact 1-loop beta coefficients (b_1, b_2, b_3) for SM with 3 gen and 1 Higgs doublet.
B1 = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])

# Exact 2-loop gauge-coupling matrix B_{ij} (Machacek-Vaughn).
B2 = np.array([
    [199.0 / 50.0, 27.0 / 10.0,  44.0 / 5.0],
    [  9.0 / 10.0, 35.0 /  6.0,  12.0],
    [ 11.0 / 10.0,  9.0 /  2.0, -26.0],
])

# Exact 2-loop top-Yukawa coefficients c_i.
C_YT = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0])


def mz_couplings():
    """Return initial (g_1, g_2, g_3, y_t) at mu = M_Z in GUT normalization."""
    alpha_em = 1.0 / ALPHA_EM_INV_MZ
    alpha_2 = alpha_em / SIN2_TW_MZ
    alpha_y = alpha_em / (1.0 - SIN2_TW_MZ)
    alpha_1 = (5.0 / 3.0) * alpha_y
    g1 = np.sqrt(4.0 * np.pi * alpha_1)
    g2 = np.sqrt(4.0 * np.pi * alpha_2)
    g3 = np.sqrt(4.0 * np.pi * ALPHA_S_MZ)
    return np.array([g1, g2, g3, Y_T_MZ], dtype=float)


def alpha_inv_from_g(g):
    """Return (alpha_1^{-1}, alpha_2^{-1}, alpha_3^{-1}) from gauge couplings g_i."""
    return 4.0 * np.pi / (np.asarray(g[:3], dtype=float) ** 2)


def alpha_em_inv_from_g(g):
    """Exact electroweak relation: alpha_em^{-1} = (5/3) alpha_1^{-1} + alpha_2^{-1}."""
    a1i, a2i, _ = alpha_inv_from_g(g)
    return (5.0 / 3.0) * a1i + a2i


def one_loop_analytic(t, g0=None):
    """Exact analytic 1-loop solution alpha_i^{-1}(t) = alpha_i^{-1}(0) - b_i t / (2 pi)."""
    if g0 is None:
        g0 = mz_couplings()
    return alpha_inv_from_g(g0) - B1 * (t / (2.0 * np.pi))


def _beta(state, two_loop=True):
    g1, g2, g3, yt = state
    g = np.array([g1, g2, g3], dtype=float)
    g2_sq = g ** 2
    loop1 = 1.0 / (16.0 * np.pi ** 2)
    dg = loop1 * B1 * (g ** 3)
    if two_loop:
        dg += (loop1 ** 2) * (g ** 3) * (B2 @ g2_sq - C_YT * (yt ** 2))
    # 1-loop top Yukawa RGE (adequate for 2-loop gauge feedback).
    dyt = loop1 * yt * (4.5 * yt ** 2 - 8.0 * g2_sq[2] - 2.25 * g2_sq[1] - (17.0 / 20.0) * g2_sq[0])
    return np.array([dg[0], dg[1], dg[2], dyt], dtype=float)


def integrate_rge(t_max, steps=2000, two_loop=True, g0=None):
    """Integrate SM RGEs from t=0 (M_Z) to t=t_max using classic RK4."""
    if g0 is None:
        g0 = mz_couplings()
    dt = float(t_max) / steps
    ts = np.linspace(0.0, t_max, steps + 1)
    states = np.empty((steps + 1, 4), dtype=float)
    states[0] = g0
    y = g0.copy()
    for i in range(steps):
        k1 = _beta(y, two_loop=two_loop)
        k2 = _beta(y + 0.5 * dt * k1, two_loop=two_loop)
        k3 = _beta(y + 0.5 * dt * k2, two_loop=two_loop)
        k4 = _beta(y + dt * k3, two_loop=two_loop)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        states[i + 1] = y
    return ts, states


def find_12_crossing(two_loop=True, steps=4000):
    """Find scale mu_{12} (GeV) where alpha_1^{-1} == alpha_2^{-1}, and the SU(3) gap."""
    t_max = np.log(M_PL / M_Z)
    ts, states = integrate_rge(t_max, steps=steps, two_loop=two_loop)
    a_inv = 4.0 * np.pi / (states[:, :3] ** 2)
    diff = a_inv[:, 0] - a_inv[:, 1]
    idx = int(np.where(diff[:-1] * diff[1:] <= 0.0)[0][0])
    # Linear interpolation on the bracket [idx, idx+1].
    frac = diff[idx] / (diff[idx] - diff[idx + 1])
    t_cross = ts[idx] + frac * (ts[idx + 1] - ts[idx])
    a12 = a_inv[idx, 0] + frac * (a_inv[idx + 1, 0] - a_inv[idx, 0])
    a3 = a_inv[idx, 2] + frac * (a_inv[idx + 1, 2] - a_inv[idx, 2])
    return {
        "t": float(t_cross),
        "mu_gev": float(M_Z * np.exp(t_cross)),
        "alpha12_inv": float(a12),
        "alpha3_inv": float(a3),
        "rel_gap_3": float((a3 - a12) / a12),
    }
