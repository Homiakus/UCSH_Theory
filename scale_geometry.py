"""Mass-preserving block compression with local and shuffled controls."""
import csv
import sys
import numpy as np
from adaptive_geometry import dimensions, lap, span
from ricci_geometry import regular


def match(w, rng):
    """Random greedy maximal matching on the current support."""
    labels = np.full(len(w), -1)
    count = 0
    for i in rng.permutation(len(w)):
        if labels[i] >= 0:
            continue
        labels[i] = count
        candidates = np.flatnonzero((w[i] > 0) & (labels < 0))
        if candidates.size:
            labels[rng.choice(candidates)] = count
        count += 1
    return labels


def compress(w, mass, labels):
    """Sum conductances across blocks and carry vertex mass to the next level."""
    labels = np.asarray(labels)
    if (labels.shape != (len(w),) or not np.issubdtype(labels.dtype, np.integer)
            or not np.array_equal(np.unique(labels), np.arange(len(np.unique(labels))))):
        raise ValueError("use contiguous block labels starting at zero")
    k = labels.max()+1
    i, j = np.nonzero(w)
    out = np.bincount(labels[i]*k+labels[j], weights=w[i,j],
                      minlength=k*k).reshape(k, k)
    np.fill_diagonal(out, 0)
    return out, np.bincount(labels, weights=mass)


def probe(w, mass):
    root = np.sqrt(mass)
    op = lap(w)/np.outer(root, root)
    scale = np.trace(op)/len(w)
    ev = np.linalg.eigvalsh(op/scale)
    if ev[1] <= 0:
        raise ValueError("disconnected graph")
    ev[0] = 0
    return dimensions(ev), scale, ev[1]


def common_window(curves):
    """Find widest common ±10% band around ANY constant >=1 on the scale grid."""
    low = np.max(curves, axis=0)/1.1
    high = np.min(curves, axis=0)/.9
    best = (0., 0.)
    for i in range(len(low)):
        lo = np.maximum.accumulate(np.maximum(1., low[i:]))
        hi = np.minimum.accumulate(high[i:])
        ids = np.flatnonzero(lo <= hi)
        if ids.size and ids[-1]/8 > best[0]:
            j = ids[-1]
            best = (j/8, (lo[j]+hi[j])/2)
    return best


def hierarchy(w, seed, depth=4):
    rng = np.random.default_rng(seed)
    control = np.random.default_rng(seed+1000)
    local = other = (w, np.ones(len(w)))
    yield local, other
    for _ in range(depth):
        labels = match(local[0], rng)
        local = compress(*local, labels)
        other = compress(*other, control.permutation(labels))
        yield local, other


def experiment(out):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("family size degree seed level blocks internal scale gap peak width4 common4 known_width common_width center".split())

    def record(meta, values, curves):
        curves.append(values[-1])
        width, center = common_window(curves)
        known = meta[2]/2 if meta[0] in ('blind','torus') else None
        matched = span(4+np.max(np.abs(np.array(curves)/known-1), axis=0), .1) if known else -1.
        writer.writerow(meta+[round(float(v), 9) for v in
                        [*values[:-1], curves[-1].max(), span(curves[-1]),
                         span(4+np.max(np.abs(np.array(curves)-4), axis=0)), matched, width, center]])

    # Factorized spectra, no side**d matrix allocation.
    for d in range(1, 7):
        curves = []
        for t in range(5):
            side = 512 >> t
            levels = 1-np.cos(2*np.pi*np.arange(side)/side)
            curve = d*dimensions(levels/d)
            record(['torus', 512, 2*d, 0, t, side**d],
                   [1-2.**(-t), 2*d*2.**(-t), levels[1]/d, curve], curves)
    # Same coordinate-blind algorithm on a cycle and a square torus.
    for axes in (1, 2, 4):
        side = {1: 1024, 2: 32, 4: 6}[axes]
        grid = np.arange(side**axes).reshape((side,)*axes)
        w = np.zeros((grid.size, grid.size))
        for axis in range(axes):
            w[grid, np.roll(grid, 1, axis=axis)] = 1.
        w = w + w.T
        for seed in range(4):
            history = []
            for t, ((a, m), _) in enumerate(hierarchy(w, seed)):
                curve, scale, gap = probe(a, m)
                record(['blind', grid.size, 2*axes, seed, t, len(a)],
                       [1-a.sum()/w.sum(), scale, gap, curve], history)
    for n in (256, 512, 1024):
        for degree in (3, 6):
            for seed in range(4):
                w = regular(n, degree, np.random.default_rng([n, degree, seed])).astype(float)
                histories = [[], []]
                for t, pair in enumerate(hierarchy(w, seed)):
                    for name, (a, m), history in zip(('local', 'shuffle'), pair, histories):
                        curve, scale, gap = probe(a, m)
                        record([name, n, degree, seed, t, len(a)],
                               [1-a.sum()/w.sum(), scale, gap, curve], history)


if __name__ == '__main__':
    experiment(sys.stdout)
