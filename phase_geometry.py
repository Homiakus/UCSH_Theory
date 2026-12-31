"""Connected labelled graph ensemble with variable edge count."""
import csv
import heapq
import sys
import numpy as np
from adaptive_geometry import lap, dimensions, span


def exact(n, c, rng):
    """Independent sample at beta=1 via a uniform labelled tree and extra edges."""
    if n < 2 or not 0 < c < np.inf:
        raise ValueError("invalid size or activity")
    code = rng.integers(n, size=n-2)
    degree = 1+np.bincount(code, minlength=n)
    leaves = np.flatnonzero(degree == 1).tolist()
    b = np.triu(rng.random((n, n)) < c/(n+c), 1)
    for j in code:
        i = heapq.heappop(leaves)
        b[i, j] = True
        degree[j] -= 1
        if degree[j] == 1:
            heapq.heappush(leaves, int(j))
    b[leaves[0], leaves[1]] = True
    return b | b.T


def sweep(b, c, beta, rng):
    """One shuffled heat-bath scan. Rebuild grounded inverse each sweep."""
    n = len(b)
    if not 0 < c < np.inf or not 0 <= beta < np.inf:
        raise ValueError("invalid ensemble parameters")
    b = b.copy()
    inv = np.zeros((n, n))
    inv[:-1, :-1] = np.linalg.inv(lap(b.astype(float))[:-1, :-1])
    log_z = np.log(c/n)
    ii, jj = np.triu_indices(n, 1)
    for k in rng.permutation(len(ii)):
        i, j = ii[k], jj[k]
        v = inv[:, i]-inv[:, j]
        resistance = v[i]-v[j]
        sign = -1 if b[i, j] else 1
        ratio = 1+sign*resistance
        if ratio < 1e-10:  # bridge deletion has zero weight
            continue
        log_ratio = sign*log_z + beta*np.log(ratio)
        if rng.random() < 1/(1+np.exp(-log_ratio)):
            inv -= (sign/ratio)*np.outer(v, v)
            b[i, j] = b[j, i] = not b[i, j]
    return b


def measure(b):
    n = len(b)
    degree = b.sum()/n
    levels = np.linalg.eigvalsh(lap(b.astype(float)))
    if levels[1] <= 0:
        raise ValueError("connected graph required")
    trees = np.log(levels[1:]).sum()-np.log(n)
    levels[0] = 0.
    d = dimensions(levels/degree)
    return [degree, trees/n, levels[1]/degree, d.max(), span(d), span(d, .8)]


def experiment(out):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("n c beta seed start scan degree log_trees_per_node gap peak octaves wide".split())
    for n in (24, 48, 96):
        for c in (.25, 1., 3.):
            for beta in (0, 1, 3):
                for seed in range(4):
                    rng = np.random.default_rng([n, int(100*c), beta, seed])
                    start = 'cycle' if seed % 2 == 0 else 'complete'
                    b = np.roll(np.eye(n, dtype=bool), 1, axis=1)
                    b = b | b.T if start == 'cycle' else ~np.eye(n, dtype=bool)
                    for scan in range(1, 9):
                        b = sweep(b, c, beta, rng)
                        if scan in (2, 5, 8):
                            writer.writerow([n,c,beta,seed,start,scan] +
                                            [round(float(x), 8) for x in measure(b)])
            for seed in range(32):
                rng = np.random.default_rng([n, int(100*c), 101, seed])
                writer.writerow([n,c,1,seed,'exact',0] +
                                [round(float(x), 8) for x in measure(exact(n,c,rng))])


if __name__ == '__main__':
    experiment(sys.stdout)
