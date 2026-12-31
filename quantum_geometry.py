"""Pure controlled-phase qubit graphs. Reconstruction sees only pair information."""
import csv
import sys
import numpy as np
from scipy.sparse.csgraph import shortest_path
from adaptive_geometry import lap, dimensions, span


def torus(side, axes):
    grid = np.arange(side**axes).reshape((side,)*axes)
    edges = np.zeros((grid.size, grid.size), bool)
    for axis in range(axes):
        edges[grid, np.roll(grid, 1, axis=axis)] = True
    return edges | edges.T


def pair_state(a, b, common, linked, theta):
    """a,b count exclusive external neighbors, common counts shared ones."""
    x = np.array([0, 0, 1, 1])
    y = np.array([0, 1, 0, 1])
    def delta(z):
        return z[:, None]-z[None, :]
    def factor(z):
        return (1+np.exp(1j*theta*delta(z)))/2
    phase = np.exp(1j*theta*linked*delta(x*y))
    return phase*factor(x)**a*factor(y)**b*factor(x+y)**common/4


def entropy(rho):
    p = np.linalg.eigvalsh(rho)
    if p.min() < -1e-10 or abs(p.sum()-1) > 1e-10:
        raise ValueError("invalid density spectrum")
    p = p[p > 1e-14]
    return -p @ np.log2(p)


def diagnostics(rho):
    r = rho.reshape(2, 2, 2, 2)
    s = entropy(rho)
    mi = entropy(r.trace(axis1=1, axis2=3))+entropy(r.trace(axis1=0, axis2=2))-s
    pt = r.transpose(0, 3, 2, 1).reshape(4, 4)
    negativity = -np.minimum(np.linalg.eigvalsh(pt), 0).sum()
    h = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    basis = np.kron(h,h)
    def measured(u):
        z = np.diag(u).real.reshape(2, 2).clip(min=0)
        product = np.outer(z.sum(1), z.sum(0))
        ok = z > 1e-14
        return np.sum(z[ok]*np.log2(z[ok]/product[ok]))
    return np.array([mi, negativity, s, measured(basis @ rho @ basis.T),
                     measured(rho)]).clip(min=0)


def correlations(edges, theta):
    n = len(edges)
    degree = edges.sum(1)
    shared = edges.astype(int) @ edges.astype(int)
    i, j = np.triu_indices(n, 1)
    link = edges[i,j].astype(int)
    both = shared[i,j]
    keys = np.stack([degree[i]-link-both, degree[j]-link-both, both, link], axis=1)
    types, labels = np.unique(keys, axis=0, return_inverse=True)
    values = []
    for key in types:
        unconditional = diagnostics(pair_state(*key, theta))
        # Conditioning on all other Z outcomes leaves only local phases
        # besides the two-site gate. Negativity is independent of the outcome.
        conditional = diagnostics(pair_state(0, 0, 0, key[-1], theta))[1]
        values.append([*unconditional, conditional])
    values = np.asarray(values)
    out = np.zeros((6,n,n))
    out[:, i, j] = values[labels.ravel()].T
    return out+out.transpose(0,2,1)


def strongest(scores, tol=1e-10):
    """Keep global strongest ties, reject a numerically empty signal."""
    return (scores > tol) & (scores >= scores.max()-tol)


def geometry(edges):
    """Volume slope, diffusion entropy slope, spectral slope and 4D width."""
    dist = shortest_path(edges, directed=False)
    if not np.isfinite(dist).all():
        return ['NA']*4
    balls = [(dist <= r).sum(axis=1).mean() for r in (1, 2)]
    volume = np.log2(balls[1]/balls[0])
    op = lap(edges.astype(float))
    ev, v = np.linalg.eigh(op)
    ev[0] = 0.
    # Average Shannon entropy of diffusion from a uniformly chosen origin.
    def h(s):
        p = ((v*np.exp(-s*ev)) @ v.T).clip(min=0)
        return -np.sum(p*np.log(np.maximum(p, 1e-300)))/len(p)
    info = 2*(h(2)-h(1))/np.log(2)
    heat = np.exp(-ev)
    spectral = -2*np.log2(heat@heat/heat.sum())
    return [volume, info, spectral, span(dimensions(ev))]


def experiment(out):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("axes side theta_pi channel max_score pair_entropy edge_mi f1 volume info spectral width4".split())
    for axes, side in [(1,64),(1,128),(2,12),(2,20),(3,6),(3,8),(4,4)]:
        cache = {}
        ref = torus(side, axes)
        perm = np.random.default_rng(side).permutation(len(ref))
        ref = ref[np.ix_(perm,perm)]
        for t in (1/8, 1/4, 1/2, 3/4, 1):
            mi, neg, s, xmi, zmi, cond = correlations(ref, t*np.pi)
            for name, scores in [('MI',mi), ('negativity',neg), ('X',xmi),
                                 ('Z',zmi), ('conditional',cond)]:
                pred = strongest(scores)
                f1 = 2*(pred & ref).sum()/(pred.sum()+ref.sum())
                key = np.packbits(pred).tobytes()
                if key not in cache:
                    cache[key] = geometry(pred)
                row = [scores.max(), s[ref].mean(), mi[ref].mean(), f1, *cache[key]]
                writer.writerow([axes,side,t,name]+[round(float(x),9) if x!='NA' else x for x in row])


if __name__ == '__main__':
    experiment(sys.stdout)
