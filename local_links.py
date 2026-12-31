"""Variable-valence edge qubits with incident-edge repulsion."""
import csv
import sys
import numpy as np
from scipy.special import expit
from scipy.sparse.csgraph import connected_components
from adaptive_geometry import lap, dimensions, span


def sweep(b, h, j, rng):
    """Random scan without replacement, one conditional draw per edge."""
    out = b.copy()
    d = out.sum(1, dtype=int)
    u, v = np.triu_indices(len(b), 1)
    uniforms = rng.random(len(u))
    for k in rng.permutation(len(u)):
        x, y = u[k], v[k]
        old = int(out[x,y])
        prob = expit(h-j*(d[x]+d[y]-2*old))
        new = int(uniforms[k] < prob)
        out[x,y] = out[y,x] = new
        d[x] += new-old
        d[y] += new-old
    return out


def control(n, m, rng):
    """Uniform graph conditional on exactly m edges."""
    i, j = np.triu_indices(n,1)
    pick = rng.choice(len(i), int(m), replace=False)
    b = np.zeros((n,n), bool)
    b[i[pick], j[pick]] = True
    return b | b.T


def observables(b):
    deg = b.sum(1)
    count, labels = connected_components(b, directed=False)
    eigen = np.linalg.eigvalsh(lap(b.astype(float)))
    eigen[:count] = 0.
    width = span(dimensions(eigen/deg.mean())) if deg.sum() else 0.
    return [int(b.sum()//2), deg.var(), int((deg==0).sum()), count,
            np.bincount(labels).max()/len(b), eigen[1], width]


def exact(n, h, j):
    """Small full Hilbert space. Sum of conditional complementary projectors."""
    if not 2 <= n <= 5:
        raise ValueError("dense check restricted to 2..5 vertices")
    i, k = np.triu_indices(n,1)
    m = len(i)
    idx = np.arange(1 << m)
    bits = ((idx[:,None] >> np.arange(m)) & 1)
    deg = bits @ (np.eye(n)[i]+np.eye(n)[k])
    logw = h*bits.sum(1)-j*(deg*(deg-1)).sum(1)/2
    psi = np.exp((logw-logw.max())/2)
    psi /= np.linalg.norm(psi)
    H = np.zeros((len(idx),len(idx)))
    for e,(u,v) in enumerate(zip(i,k)):
        lo = idx[bits[:,e]==0]
        hi = lo+(1<<e)
        p = expit(h-j*(deg[lo,u]+deg[lo,v]))
        H[lo,lo] += p
        H[hi,hi] += 1-p
        H[lo,hi] = H[hi,lo] = -np.sqrt(p*(1-p))
    return H, psi


def experiment(out, small):
    writer = csv.writer(small, lineterminator="\n")
    writer.writerow("n h j ground gap residual".split())
    for n in (3,4,5):
        for h in (-2,0,2,4):
            for j in (0,1,2):
                H, psi = exact(n,h,j)
                ev = np.linalg.eigvalsh(H)
                writer.writerow([n,h,j,ev[0],ev[1]-ev[0],np.linalg.norm(H@psi)])
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("n h j seed start scan mode edges degree_var isolated components largest_fraction gap width4".split())
    for n in (32,64,128):
        for h in (-2,0,2,4):
            for j in (1,2):
                for seed in range(8):
                    rng = np.random.default_rng([n,h+2,j,seed])
                    b = np.zeros((n,n),bool) if seed%2==0 else ~np.eye(n,dtype=bool)
                    for scan in range(1, 21):
                        b = sweep(b,h,j,rng)
                        if scan in (10,20):
                            other = control(n,b.sum()//2,np.random.default_rng([n,h+2,j,seed,scan]))
                            for mode, graph in [('local',b),('uniform',other)]:
                                vals = observables(graph)
                                writer.writerow([n,h,j,seed,seed%2,scan,mode]+
                                                [round(float(x),9) for x in vals])


if __name__ == '__main__':
    with open(sys.argv[1], 'w', newline='') as small:
        experiment(sys.stdout, small)
