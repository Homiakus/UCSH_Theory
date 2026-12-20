"""Reduced two-mode boundary response, manuscript section 20."""
import numpy as np

M = np.array([[2., .3], [.3, 3.]])
C = np.array([[.6, .2], [.1, .7]])
J = np.array([[1., 0., 0., 1.], [0., 1., -1., 0.]])


def response(u, coupling=C, source=J):
    """Upper z lip. Rows of V label outgoing continuum species."""
    if not np.isfinite(u) or u <= 1:
        raise ValueError("open continuum requires finite u > 1")
    k = np.sqrt(u-1)
    inverse = M-u*np.eye(2)-1j*(coupling@coupling.T)/k
    modes = np.linalg.solve(inverse, source)
    return source.conj().T@modes, np.sqrt(2/k)*coupling.T@modes


def currents(p, q, a, b):
    """Normalized scalar and alternating contractions, ordered beams."""
    metric = np.diag([1., -1., -1., -1.])
    pq = p@metric@q
    if pq == 0:
        raise ValueError("degenerate beam pair")
    return np.array([(p@metric@b)*(q@metric@a)/pq-a@metric@b,
                     -np.linalg.det(np.stack([p, q, a, b]))/pq])
