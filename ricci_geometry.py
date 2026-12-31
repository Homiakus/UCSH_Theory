"""Lazy Ollivier transport on connected regular graphs, with metric controls."""
import csv
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import shortest_path
from adaptive_geometry import lap, dimensions, span


def regular(n, degree, rng):
    """Mix a circulant by degree-preserving switches; no uniformity claim."""
    if not 2 <= degree < n or n*degree % 2:
        raise ValueError("invalid degree")
    b = np.zeros((n, n), bool)
    for k in range(1, degree//2+1):
        b |= np.roll(np.eye(n, dtype=bool), k, axis=1)
    if degree % 2:
        b |= np.roll(np.eye(n, dtype=bool), n//2, axis=1)
    b |= b.T.copy()
    edges = np.argwhere(np.triu(b, 1))
    for _ in range(12*len(edges)):
        p, q = rng.integers(len(edges), size=2)
        i, j = edges[p]
        k, l = edges[q]
        if rng.integers(2):
            k, l = l, k
        if len({i,j,k,l}) < 4 or b[i,k] or b[j,l]:
            continue
        b[i,j] = b[j,i] = b[k,l] = b[l,k] = False
        b[i,k] = b[k,i] = b[j,l] = b[l,j] = True
        edges[p], edges[q] = (i,k), (j,l)
    return b


def surface_fraction(weights, threshold):
    """Fraction of vertices with a single cycle as link in the flag complex."""
    cutoff = threshold*weights.max(axis=1)
    b = (weights > 0) & (weights >= np.maximum.outer(cutoff, cutoff))
    hits = 0
    for row in b:
        v = np.flatnonzero(row)
        if len(v) < 4:
            continue
        link = b[np.ix_(v, v)]
        if (link.sum(1) == 2).all() and np.isfinite(shortest_path(link)).all():
            hits += 1
    return hits/len(b)


class Geometry:
    def __init__(self, b):
        b = np.asarray(b, bool)
        if (b.ndim != 2 or not b.size or not np.array_equal(b, b.T)
                or b.diagonal().any() or np.unique(b.sum(1)).size != 1
                or not np.isfinite(shortest_path(b, directed=False)).all()):
            raise ValueError("expected connected simple regular graph")
        self.n = len(b)
        self.i, self.j = np.nonzero(np.triu(b, 1))
        d = int(b[0].sum())
        if not d:
            raise ValueError("need edges")
        self.atoms = np.array([[i]*d + list(np.flatnonzero(row))
                               for i, row in enumerate(b)])
        self.links = b

    def matrix(self, values):
        a = np.zeros((self.n, self.n))
        a[self.i, self.j] = a[self.j, self.i] = values
        return a

    def transport(self, lengths):
        if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0):
            raise ValueError("positive lengths required")
        d = shortest_path(self.matrix(lengths), directed=False)
        costs = d[self.atoms[self.i, :, None], self.atoms[self.j, None, :]]
        w = np.empty(len(costs))
        for t, cost in enumerate(costs):
            rows, cols = linear_sum_assignment(cost)
            w[t] = cost[rows, cols].mean()
        return d[self.i, self.j], w

    def update(self, lengths):
        distance, w = self.transport(lengths)
        new = (distance+w)/2
        return new/new.mean()

    def measure(self, lengths):
        conductance = self.matrix(1/lengths)
        p = conductance / conductance.sum(1)[:, None]
        entropy = -np.sum(p[self.links]*np.log(p[self.links]))/self.n
        closure = np.sum((p @ p)*self.links)/self.n
        levels = np.linalg.eigvalsh(lap(conductance*self.n/conductance.sum()))
        levels[0] = 0
        d = dimensions(levels)
        return [np.exp(entropy), closure, levels[1], d.max(), span(d), span(d,.8),
                surface_fraction(conductance, .5), surface_fraction(conductance, .8)]


def experiment(out):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("n degree seed mode step effective_neighbors closure gap peak octaves wide surface50 surface80".split())
    for n in (48, 96, 192, 384):
        for degree in (3, 6):
            for seed in range(5):
                rng = np.random.default_rng([n, degree, seed])
                g = Geometry(regular(n, degree, rng))
                lengths = np.ones(len(g.i))
                for step in range(25):
                    if step in (0, 6, 12, 24):
                        for mode in (['base'] if not step else ['flow', 'shuffle']):
                            x = lengths if mode != 'shuffle' else rng.permutation(lengths)
                            writer.writerow([n,degree,seed,mode,step] +
                                            [round(float(v), 9) for v in g.measure(x)])
                    if step < 24:
                        lengths = g.update(lengths)


if __name__ == '__main__':
    experiment(sys.stdout)
