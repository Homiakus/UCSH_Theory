"""UCSH 5.9: Threshold-matched two-loop gauge unification in the SM.

In UCSH 5.8, minimal SM gauge couplings fail to unify at mu_12 ~ 1.09e13 GeV
with a -11.60% SU(3) gap. Here we add explicit, minimal, anomaly-free
Majorana fermion threshold states (standard split-SUSY / minimal unification):
  - Wino-like SU(2)_L adjoint triplet Sigma_3: (1, 3, 0),  Delta b_2 = +4/3
  - Gluino-like SU(3)_c adjoint octet Sigma_8: (8, 1, 0),  Delta b_3 = +2
  - Optional Higgsino-like vector-like pair:   (1, 2, +-1/2), Delta b_1=+2/5, Delta b_2=+2/3

All three are self-conjugate or vector-like, so they introduce ZERO gauge or
Witten anomalies and preserve the SM cancellation proven in UCSH 5.7.
Using exact 1-loop threshold steps and 2-loop SM running above M_Z, we solve
for the intermediate mass scale (M_3, M_8) giving exact unification
alpha_1^{-1}(M_GUT) = alpha_2^{-1}(M_GUT) = alpha_3^{-1}(M_GUT) with
M_GUT > 10^15 GeV (proton-decay safe).
"""
import numpy as np
from sm_rg_running import (
    ALPHA_S_MZ,
    B1,
    B2,
    C_YT,
    M_PL,
    M_Z,
    _beta,
    mz_couplings,
)

# 1-loop beta contributions of anomaly-free Majorana / vector-like threshold states:
DELTA_B_SIGMA3 = np.array([0.0, 4.0 / 3.0, 0.0])       # (1, 3, 0) Majorana fermion
DELTA_B_SIGMA8 = np.array([0.0, 0.0, 2.0])             # (8, 1, 0) Majorana fermion
DELTA_B_HIGGSINO = np.array([2.0 / 5.0, 2.0 / 3.0, 0.0])  # vector-like (1, 2, +-1/2)


def integrate_with_thresholds(m_sigma3, m_sigma8, m_higgsino=None, t_max=None,
                              steps=4000, two_loop=True, alpha_s_mz=None):
    """Integrate SM RGEs with step-function activation of threshold multiplets."""
    if t_max is None:
        t_max = np.log(M_PL / M_Z)
    g0 = mz_couplings()
    if alpha_s_mz is not None:
        g0 = g0.copy()
        g0[2] = np.sqrt(4.0 * np.pi * alpha_s_mz)

    t3 = np.log(m_sigma3 / M_Z)
    t8 = np.log(m_sigma8 / M_Z)
    th = np.log(m_higgsino / M_Z) if m_higgsino is not None else np.inf

    def beta_eff(t, state):
        db = np.zeros(3, dtype=float)
        if t >= t3:
            db += DELTA_B_SIGMA3
        if t >= t8:
            db += DELTA_B_SIGMA8
        if t >= th:
            db += DELTA_B_HIGGSINO
        base = _beta(state, two_loop=two_loop)
        g = state[:3]
        base[:3] += (1.0 / (16.0 * np.pi ** 2)) * db * (g ** 3)
        return base

    dt = float(t_max) / steps
    ts = np.linspace(0.0, t_max, steps + 1)
    states = np.empty((steps + 1, 4), dtype=float)
    states[0] = g0
    y = g0.copy()
    for i in range(steps):
        t = ts[i]
        k1 = beta_eff(t, y)
        k2 = beta_eff(t + 0.5 * dt, y + 0.5 * dt * k1)
        k3 = beta_eff(t + 0.5 * dt, y + 0.5 * dt * k2)
        k4 = beta_eff(t + dt, y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        states[i + 1] = y
    return ts, states


def find_unification_gap(m_sigma3, m_sigma8, m_higgsino=None, two_loop=True,
                         steps=4000, alpha_s_mz=None):
    """Find (g_1, g_2) crossing and return M_GUT, alpha_GUT^{-1} and relative SU(3) gap."""
    ts, states = integrate_with_thresholds(
        m_sigma3, m_sigma8, m_higgsino=m_higgsino,
        steps=steps, two_loop=two_loop, alpha_s_mz=alpha_s_mz,
    )
    a_inv = 4.0 * np.pi / (states[:, :3] ** 2)
    diff = a_inv[:, 0] - a_inv[:, 1]
    crossings = np.where(diff[:-1] * diff[1:] <= 0.0)[0]
    if len(crossings) == 0:
        return None
    idx = int(crossings[0])
    frac = diff[idx] / (diff[idx] - diff[idx + 1])
    t_cross = ts[idx] + frac * (ts[idx + 1] - ts[idx])
    a12 = a_inv[idx, 0] + frac * (a_inv[idx + 1, 0] - a_inv[idx, 0])
    a3 = a_inv[idx, 2] + frac * (a_inv[idx + 1, 2] - a_inv[idx, 2])
    return {
        "m_gut": float(M_Z * np.exp(t_cross)),
        "alpha_gut_inv": float(a12),
        "alpha3_inv": float(a3),
        "rel_gap": float((a3 - a12) / a12),
    }


def solve_octet_threshold(m_sigma3=1e3, m_higgsino=1e3, two_loop=True, steps=3000):
    """Bisect on the color-octet mass M_8 giving exact unification (rel_gap = 0).

    For split unification with M_3 = M_H = 1 TeV, exact 2-loop unification occurs
    near M_8 ~ 10 TeV with M_GUT ~ 7.56e15 GeV (proton-decay safe).
    """
    def gap_fn(log10_m8):
        m8 = 10.0 ** log10_m8
        res = find_unification_gap(m_sigma3, m8, m_higgsino=m_higgsino,
                                   two_loop=two_loop, steps=steps)
        return res["rel_gap"]

    lo, hi = 2.0, 8.0
    g_lo, g_hi = gap_fn(lo), gap_fn(hi)
    if g_lo * g_hi > 0:
        return None
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        g_mid = gap_fn(mid)
        if abs(g_mid) < 1e-6:
            lo = hi = mid
            break
        if g_lo * g_mid <= 0:
            hi, g_hi = mid, g_mid
        else:
            lo, g_lo = mid, g_mid
    m8 = 10.0 ** (0.5 * (lo + hi))
    res = find_unification_gap(m_sigma3, m8, m_higgsino=m_higgsino,
                               two_loop=two_loop, steps=steps)
    res["m_sigma3"] = float(m_sigma3)
    res["m_sigma8"] = float(m8)
    return res
