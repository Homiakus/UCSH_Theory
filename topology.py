"""Local edge slides with or without stationary current feedback."""
import csv
import sys
import numpy as np
from adaptive_geometry import circulation, lap, dimensions, span


def initial(n, degree, seed):
    if not (2 <= degree < n-1 and n*degree % 2 == 0):
        raise ValueError("need a realizable mean degree and a noncomplete graph")
    rng = np.random.default_rng(seed)
    b = np.zeros((n, n), bool)
    for i in range(1, n):
        b[rng.integers(i), i] = True
    i, j = np.nonzero(np.triu(~b, 1))
    take = rng.choice(len(i), n*degree//2-n+1, replace=False)
    b[i[take], j[take]] = True
    a = rng.standard_normal((n, n))
    return b | b.T, a-a.T


def slide(b, scores, rng):
    """Replace i-j by i-k along i-j-k. Mutates adjacency only."""
    # Find a center with two nonadjacent neighbors.
    for j in rng.permutation(len(b)):
        v = np.flatnonzero(b[j])
        if len(v) < 2:
            continue
        x, y = np.nonzero(np.triu(~b[np.ix_(v, v)], 1))
        if len(x):
            pick = rng.integers(len(x))
            i, k = v[x[pick]], v[y[pick]]
            if rng.integers(2):
                i, k = k, i
            if scores[i, j] > scores[k, j]:
                i, k = k, i
            b[i, j] = b[j, i] = False
            b[i, k] = b[k, i] = True
            return
    raise ValueError("no open wedge")


def evolve(base, a, seed, mode, sweeps=3, refresh=8):
    if mode not in ('random', 'flow'):
        raise ValueError(mode)
    rng = np.random.default_rng(seed+10000)
    b = base.copy()
    m = int(b.sum())//2
    degree = 2*m/len(b)
    scores = np.zeros_like(a, dtype=float)
    for _ in range(sweeps):
        for t in range(m):
            if mode == 'flow' and t % refresh == 0:
                scores = np.abs(circulation(b/degree, a))
                scores[scores < 1e-12] = 0.
                scores = scores.round(12)
            slide(b, scores, rng)
        yield b.copy()


def metrics(b, base):
    levels = np.linalg.eigvalsh(lap(b/(b.sum()/len(b))))
    levels[0] = 0.
    d = dimensions(levels)
    deg = b.sum(1)
    x = b.astype(float)
    transitivity = ((x @ x)*x).sum() / (deg @ (deg-1))
    return ((b & base).sum()/base.sum(), transitivity, levels[1],
            d.max(), span(d), span(d, .8))


def experiment(out):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("n degree seed mode sweep retained transitivity gap peak octaves wide".split())
    for n in (32, 64, 128):
        for degree in (3, 6, 9):
            for seed in range(6):
                base, a = initial(n, degree, seed)
                def record(mode, t, b):
                    writer.writerow([n, degree, seed, mode, t] +
                                    [round(float(x), 8) for x in metrics(b, base)])
                record("base", 0, base)
                for mode in ("random", "flow", "fresh"):
                    drive = "flow" if mode == "fresh" else mode
                    refresh = 1 if mode == "fresh" else 8
                    for t, b in enumerate(evolve(base, a, seed, drive, refresh=refresh), 1):
                        record(mode, t, b)


if __name__ == '__main__':
    experiment(sys.stdout)
