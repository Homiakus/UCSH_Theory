"""Fixed-support adaptive traffic experiment. Run with OPENBLAS_NUM_THREADS=1."""
import csv
import sys
import numpy as np

SCALES = 2.**(np.arange(-48, 121)/8)


def network(n, seed):
    """Random recursive tree plus random chords; mean weighted degree one."""
    rng = np.random.default_rng(seed)
    mask = np.triu(rng.random((n, n)) < 4/n, 1)
    for i in range(1, n):
        mask[rng.integers(i), i] = True
    w = mask * rng.uniform(.5, 1.5, (n, n))
    w = w+w.T
    a = rng.standard_normal((n, n))
    return n*w/w.sum(), a-a.T


def lap(w):
    return np.diag(w.sum(1))-w


def circulation(w, a):
    """Project a fixed antisymmetric drive onto weighted cycle space."""
    h = np.zeros(len(w))
    h[1:] = np.linalg.solve(lap(w)[1:, 1:], (w*a).sum(1)[1:])
    residual = a - (h[:, None]-h[None, :])
    return .8*w*residual/max(1., np.max(abs(residual[w > 0])))


def step(w, w0, a, gain):
    if not 0 <= gain <= 1:
        raise ValueError("gain outside [0,1]")
    k = circulation(w, a)
    target = w0 + gain*10*abs(k)
    return .75*w + .25*len(w)*target/target.sum()


def dimensions(levels):
    heat = np.exp(-np.outer(SCALES, levels))
    return 2*SCALES*(heat @ levels)/heat.sum(axis=1)


def curve(w):
    levels = np.linalg.eigvalsh(lap(w))
    levels[0] = 0.
    return dimensions(levels)


def span(d, tolerance=.4):
    """Longest contiguous in-band run, in octaves."""
    indices = np.flatnonzero(np.abs(d-4) <= tolerance)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1)
    return max(0, max(map(len, runs))-1)/8


def experiment(out):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(['n','seed','gain','step','peak','octaves','wide_octaves',
                     'relative_change','effective_degree'])
    for n in (32, 64, 128, 256):
        for seed in range(8):
            base, a = network(n, seed)
            for gain in (0., .25, 1.):
                w = base
                for t in range(1, 321):
                    new = step(w, base, a, gain) if gain else w
                    if t in (20, 40, 80, 320) and (gain or t == 80):
                        d = curve(new)
                        change = np.linalg.norm(new-w)/np.linalg.norm(w)
                        degree = np.mean(new.sum(1)**2/(new**2).sum(1))
                        writer.writerow([n, seed, gain, t, round(float(d.max()), 6),
                                         span(d), span(d, .8), round(float(change), 9),
                                         round(float(degree), 5)])
                    w = new


if __name__ == "__main__":
    experiment(sys.stdout)
