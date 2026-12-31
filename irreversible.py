"""Stationary Markov flux and a reversible spectral probe (row convention)."""
from dataclasses import dataclass
import numpy as np
from information_geometry import spectrum


@dataclass(frozen=True)
class Arrow:
    stationary: np.ndarray
    current: np.ndarray
    affinity: np.ndarray
    production: float
    laplacian: np.ndarray


def analyze(rates):
    """Finite continuous-time chain, zero diagonal and connected paired support."""
    r = np.asarray(rates, float)
    if (r.ndim != 2 or len(r) < 2 or r.shape[0] != r.shape[1]
            or not np.isfinite(r).all() or (r < 0).any() or r.diagonal().any()):
        raise ValueError("expected finite nonnegative rates with zero diagonal")
    edges = r > 0
    if not np.array_equal(edges, edges.T):
        raise ValueError("unpaired edges")
    seen = {0}
    todo = [0]
    while todo:
        for j in np.flatnonzero(edges[todo.pop()]):
            if j not in seen:
                seen.add(j)
                todo.append(j)
    if len(seen) < len(r):
        raise ValueError("disconnected chain")
    q = r - np.diag(r.sum(axis=1))
    system = q.T.copy()
    system[-1] = 1.
    pi = np.linalg.solve(system, np.eye(len(r))[-1])
    if (not np.isfinite(pi).all() or np.min(pi) <= 0
            or np.max(abs(pi @ q)) > 1e-10 * r.max()):
        raise ValueError("unresolved stationary distribution")
    flux = pi[:, None]*r
    if (flux[edges] <= 0).any():
        raise ValueError("flux underflow")
    logs = np.zeros_like(r)
    logs[edges] = np.log(flux[edges])
    a = logs - logs.T
    j = flux - flux.T
    w = (flux + flux.T)/2
    root = np.sqrt(pi)
    lap = (np.diag(w.sum(axis=1))-w)/np.outer(root, root)
    return Arrow(pi, j, a, float(np.sum(j*a)/2), lap)


def torus(side, d, bias):
    """Analytic production and symmetric spectrum without a dense generator."""
    if (not isinstance(side, int) or side < 3 or not isinstance(d, int)
            or d < 1 or not abs(bias) < 1):
        raise ValueError("invalid torus or drive")
    axis = 4*np.sin(np.pi*np.arange(side)/side)**2
    levels = np.zeros(1)
    for _ in range(d):
        levels = np.add.outer(levels, axis).ravel()
    return 2*bias*(np.log1p(bias)-np.log1p(-bias)), levels


if __name__ == "__main__":
    print("side d N production d_s(2) d_s(5) d_s(10)")
    for side, d in [(64, 2), (16, 3), (8, 4), (4, 6)]:
        sigma, levels = torus(side, d, .5)
        print(side, d, len(levels), *(f"{v:.6f}" for v in
              [sigma] + [spectrum(levels, s).dimension for s in (2, 5, 10)]))
