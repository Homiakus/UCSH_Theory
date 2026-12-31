"""Conditional reconstruction on the affine span of square-root states."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Frame:
    clock: np.ndarray
    axis: np.ndarray
    metric: np.ndarray
    coordinates: np.ndarray

    def precedes(self, i, j, tol=1e-10):
        """Strict timelike relation, with a relative margin near the null cone."""
        v = self.coordinates[j] - self.coordinates[i]
        return bool(v @ self.axis > 0 and v @ self.metric @ v > tol*(v @ v))


def reconstruct(states, rates, tol=1e-10):
    """Use complete bidirectional rates. Reject circulation and unresolved clocks."""
    p, r = np.asarray(states, float), np.asarray(rates, float)
    if not 0 < tol < 1:
        raise ValueError("invalid tolerance")
    if (p.ndim != 2 or len(p) < 2 or not np.isfinite(p).all()
            or np.any(p < 0) or np.max(abs(p.sum(1)-1)) > tol):
        raise ValueError("expected probability rows")
    n = len(p)
    if r.shape != (n, n) or not np.isfinite(r).all() or np.any(r < 0):
        raise ValueError("invalid rates")
    r = r.copy()
    np.fill_diagonal(r, 1)
    if np.any(r <= 0):
        raise ValueError("all off-diagonal rates must be positive")
    a = np.log(r)
    a = a - a.T
    clock = a.mean(axis=0)
    threshold = tol * max(1., np.max(abs(a)))
    if np.max(abs(a - (clock[None, :] - clock[:, None]))) > threshold:
        raise ValueError("cycle circulation")
    if np.max(abs(clock)) <= threshold:
        raise ValueError("no resolved clock")
    x = np.sqrt(p)
    x -= x.mean(axis=0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    keep = s > tol * max(1., s[0])
    z = u[:, keep] * s[keep]
    if z.shape[1] < 2:
        raise ValueError("need at least two independent directions")
    gradient = (u[:, keep].T @ clock) / s[keep]
    if np.max(abs(z @ gradient - clock)) > threshold:
        raise ValueError("clock is not affine on this span")
    axis = gradient / np.linalg.norm(gradient)
    return Frame(clock, axis, 2*np.outer(axis, axis)-np.eye(len(axis)), z)


def example():
    p = np.eye(5)
    # A reversible bias toward state 4. No physical arrow is assumed.
    rates = np.ones((5, 5))
    rates[:, 4] = 2
    np.fill_diagonal(rates, 0)
    return p, rates


if __name__ == "__main__":
    frame = reconstruct(*example())
    print("clock", frame.clock)
    print("metric eigenvalues", np.linalg.eigvalsh(frame.metric))
    print("strict timelike pairs", [(i, j) for i in range(5) for j in range(5)
                                   if frame.precedes(i, j)])
