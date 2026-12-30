"""Finite spectral measures and coordinate-free information graphs for UCSH."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Spectrum:
    log_heat: float
    entropy: float
    dimension: float
    fisher: float
    flow: float
    f: float
    g: float


def spectrum(levels, s, weights=None):
    """Use natural logs, trace weights and normalized filters F/H and G/H."""
    levels = np.asarray(levels, dtype=float)
    w = np.ones_like(levels) if weights is None else np.asarray(weights, dtype=float)
    if (levels.ndim != 1 or not levels.size or levels.shape != w.shape
            or not np.isfinite(levels).all() or np.any(levels < 0)
            or not np.isfinite(w).all() or np.any(w <= 0)
            or not np.isfinite(s) or s <= 0):
        raise ValueError("Expected positive scale and weights, nonnegative finite vector of levels")
    u = s * levels
    if not np.isfinite(u).all():
        raise OverflowError("Scaled levels outside float range")
    # Shift before summing so the raw heat trace may underflow safely.
    offset = u.min()
    centered = u - offset
    log_z = np.logaddexp.reduce(np.log(w) - centered)
    p = np.exp(np.log(w) - centered - log_z)
    mean = p @ centered
    fisher = p @ ((centered - mean)**2)
    d = 2 * (offset + mean)
    return Spectrum(log_z - offset, p @ (centered + log_z), d, fisher,
                    d - 2*fisher, p @ (1-u/2), p @ (u*(3-u)/2))


def information_laplacian(states, bandwidth):
    """Rows are classical distributions. Gaussian kernel of squared Hellinger distance."""
    p = np.asarray(states, dtype=float)
    if (p.ndim != 2 or not p.size or not np.isfinite(p).all() or np.any(p < 0)
            or not np.allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)
            or not np.isfinite(bandwidth) or bandwidth <= 0):
        raise ValueError("Expected probability rows and positive finite bandwidth")
    root = np.sqrt(p)
    h2 = np.maximum(0, 1 - root @ root.T)
    w = np.exp(-h2 / bandwidth)
    np.fill_diagonal(w, 0)
    return np.diag(w.sum(axis=1)) - w


if __name__ == "__main__":
    L = information_laplacian([[1, 0], [.7, .3], [.3, .7], [0, 1]], .15)
    levels = np.maximum(0, np.linalg.eigvalsh(L))
    for scale in (.01, .1, 1, 10, 100):
        print(scale, spectrum(levels, scale))
