"""UCSH 5.6: SU(3) QCD color extension of the coupled continuum model.

Unlike SU(2) (which only has the antisymmetric structure constant f^{abc}),
SU(3) possesses BOTH:
  - f^{abc}: antisymmetric adjoint channel (8_A), coupled to the 2-form (B, B~);
  - d^{abc}: symmetric adjoint channel (8_S), coupled to (F.F, F.F~)!

This module constructs all 8 Gell-Mann generators T^a = lambda^a / 2, computes
f^{abc} and d^{abc} from first principles, and evaluates the crossing- and
gauge-symmetric 4-gluon tree amplitudes in the singlet (1), symmetric octet
(8_S), and antisymmetric octet (8_A) channels with the same Section 20
propagator R(z) = [M - zI - CC^T/sqrt(1-z)]^{-1}.
"""
import numpy as np
from gauge_mixing import (
    CHANNELS,
    _contract_2forms,
    adjoint_2form_pair,
    ff_pair,
    mink_dot,
    propagator,
)
from mixing import C, M


def gell_mann_generators():
    """Return the eight 3x3 Hermitian SU(3) generators T^a = lambda^a / 2."""
    l = np.zeros((8, 3, 3), dtype=complex)
    l[0, 0, 1] = l[0, 1, 0] = 1
    l[1, 0, 1], l[1, 1, 0] = -1j, 1j
    l[2, 0, 0], l[2, 1, 1] = 1, -1
    l[3, 0, 2] = l[3, 2, 0] = 1
    l[4, 0, 2], l[4, 2, 0] = -1j, 1j
    l[5, 1, 2] = l[5, 2, 1] = 1
    l[6, 1, 2], l[6, 2, 1] = -1j, 1j
    l[7] = np.diag([1, 1, -2]) / np.sqrt(3.0)
    return 0.5 * l


def structure_constants():
    """Compute exact SU(3) tensors (f^{abc}, d^{abc}) from Tr(T^a [T^b, T^c]) and anticommutator."""
    t = gell_mann_generators()
    f = np.zeros((8, 8, 8), dtype=float)
    d = np.zeros((8, 8, 8), dtype=float)
    for a in range(8):
        for b in range(8):
            comm = t[a] @ t[b] - t[b] @ t[a]
            acomm = t[a] @ t[b] + t[b] @ t[a]
            for c in range(8):
                f[a, b, c] = float((-2j * np.trace(comm @ t[c])).real)
                d[a, b, c] = float((2.0 * np.trace(acomm @ t[c])).real)
    return f, d


F_SU3, D_SU3 = structure_constants()


def su3_color_factor(c1, c2, c3, c4, rep="8S"):
    """Exact s-channel color contraction for SU(3) color vectors in R^8."""
    if rep == "1":
        return float((c1 @ c2) * (c3 @ c4))
    if rep == "8S":
        v1 = np.einsum("abc,b,c->a", D_SU3, c1, c2)
        v2 = np.einsum("abc,b,c->a", D_SU3, c3, c4)
        return float(v1 @ v2)
    if rep == "8A":
        v1 = np.einsum("abc,b,c->a", F_SU3, c1, c2)
        v2 = np.einsum("abc,b,c->a", F_SU3, c3, c4)
        return float(v1 @ v2)
    raise ValueError(f"unknown SU(3) representation: {rep}")


def su3_symmetric_amplitude(p, a, c, rep="8S", mass=M, coupling=C, scale=1.0):
    """Crossing- and gauge-symmetric 4-gluon amplitude in singlet (1) or symmetric octet (8_S)."""
    if rep not in ("1", "8S"):
        raise ValueError("rep must be '1' or '8S'")
    out = 0.0j
    for i, j, k, l in CHANNELS:
        col = su3_color_factor(c[i], c[j], c[k], c[l], rep=rep)
        if col == 0.0:
            continue
        z = mink_dot(p[i] + p[j], p[i] + p[j]) / scale
        s1 = ff_pair(p[i], a[i], p[j], a[j])
        s2 = ff_pair(p[k], a[k], p[l], a[l])
        out += col * (s1 @ propagator(z, mass=mass, coupling=coupling) @ s2)
    return out


def su3_adjoint_8a_amplitude(p, a, c, mass=M, coupling=C, scale=1.0):
    """Crossing- and gauge-symmetric 4-gluon amplitude in the antisymmetric octet (8_A)."""
    out = 0.0j
    for i, j, k, l in CHANNELS:
        col = su3_color_factor(c[i], c[j], c[k], c[l], rep="8A")
        if col == 0.0:
            continue
        z = mink_dot(p[i] + p[j], p[i] + p[j]) / scale
        r = propagator(z, mass=mass, coupling=coupling)
        b1 = adjoint_2form_pair(p[i], a[i], p[j], a[j])
        b2 = adjoint_2form_pair(p[k], a[k], p[l], a[l])
        pair_mat = np.array([
            [_contract_2forms(b1[m], b2[n]) for n in range(2)]
            for m in range(2)
        ], dtype=complex)
        out += col * np.sum(r * pair_mat)
    return out
