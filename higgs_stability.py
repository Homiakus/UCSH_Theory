"""UCSH 6.1: Higgs quartic RG running, vacuum stability and portal stabilization.

Integrates the coupled SM system (g_1, g_2, g_3, y_t, lambda) from PDG MS-bar
inputs at M_Z (m_h = 125.25 GeV, v = 246.22 GeV, lambda(M_Z) = m_h^2/(2 v^2) ~ 0.1294)
up to M_Pl using 1-loop exact + dominant 2-loop gauge/top feedback on lambda:

    16 pi^2 d(lambda)/dt = 24 lambda^2 + lambda (12 y_t^2 - 9 g_2^2 - (9/5) g_1^2)
                           - 6 y_t^4 + (3/8)(2 g_2^4 + (g_2^2 + (3/5) g_1^2)^2)
                           + kappa_portal^2.

Note: `kappa_portal` models a positive scalar portal coupling to the discrete
sector (Section 20/21). Setting kappa_portal = 0 reproduces the textbook SM
electroweak vacuum metastability scale mu_inst ~ 10^10 GeV.
"""
import numpy as np
from sm_rg_running import B1, B2, C_YT, M_PL, M_Z, Y_T_MZ, mz_couplings

M_H_MZ = 125.25
V_EW = 246.22
LAMBDA_MZ = (M_H_MZ ** 2) / (2.0 * V_EW ** 2)


def _beta_higgs(state, portal_k=0.0):
    g1, g2, g3, yt, lam = state
    g = np.array([g1, g2, g3], dtype=float)
    g2_sq = g ** 2
    loop1 = 1.0 / (16.0 * np.pi ** 2)

    # 2-loop gauge RGEs with top-Yukawa feedback.
    dg = loop1 * B1 * (g ** 3) + (loop1 ** 2) * (g ** 3) * (B2 @ g2_sq - C_YT * (yt ** 2))
    # 1-loop top Yukawa RGE.
    dyt = loop1 * yt * (4.5 * yt ** 2 - 8.0 * g2_sq[2] - 2.25 * g2_sq[1] - (17.0 / 20.0) * g2_sq[0])
    # 1-loop Higgs quartic RGE + optional positive scalar portal term.
    dlam = loop1 * (
        24.0 * lam ** 2
        + lam * (12.0 * yt ** 2 - 9.0 * g2_sq[1] - 1.8 * g2_sq[0])
        - 6.0 * yt ** 4
        + 0.375 * (2.0 * g2_sq[1] ** 2 + (g2_sq[1] + 0.6 * g2_sq[0]) ** 2)
        + portal_k ** 2
    )
    return np.array([dg[0], dg[1], dg[2], dyt, dlam], dtype=float)


def integrate_higgs(t_max=None, steps=2000, yt_mz=Y_T_MZ, lambda_mz=LAMBDA_MZ, portal_k=0.0):
    if t_max is None:
        t_max = np.log(M_PL / M_Z)
    g0 = mz_couplings()
    y = np.array([g0[0], g0[1], g0[2], yt_mz, lambda_mz], dtype=float)
    dt = float(t_max) / steps
    ts = np.linspace(0.0, t_max, steps + 1)
    states = np.empty((steps + 1, 5), dtype=float)
    states[0] = y
    for i in range(steps):
        k1 = _beta_higgs(y, portal_k=portal_k)
        k2 = _beta_higgs(y + 0.5 * dt * k1, portal_k=portal_k)
        k3 = _beta_higgs(y + 0.5 * dt * k2, portal_k=portal_k)
        k4 = _beta_higgs(y + dt * k3, portal_k=portal_k)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        states[i + 1] = y
    return ts, states


def instability_scale(yt_mz=Y_T_MZ, lambda_mz=LAMBDA_MZ, portal_k=0.0, steps=2000):
    """Return scale mu_inst (GeV) where lambda(mu) first turns negative, or None if stable."""
    ts, states = integrate_higgs(steps=steps, yt_mz=yt_mz, lambda_mz=lambda_mz, portal_k=portal_k)
    lam = states[:, 4]
    idx = np.where(lam < 0.0)[0]
    if len(idx) == 0:
        return None
    i = int(idx[0])
    if i == 0:
        return float(M_Z)
    frac = lam[i - 1] / (lam[i - 1] - lam[i])
    t_inst = ts[i - 1] + frac * (ts[i] - ts[i - 1])
    return float(M_Z * np.exp(t_inst))


def critical_portal_coupling(steps=1500):
    """Find minimal portal_k >= 0 keeping lambda(mu) >= 0 everywhere up to M_Pl."""
    lo, hi = 0.0, 2.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if instability_scale(portal_k=mid, steps=steps) is None:
            hi = mid
        else:
            lo = mid
    return float(hi)
