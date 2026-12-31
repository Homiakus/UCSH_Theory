"""Rewire equal-degree-sequence graphs by endpoint distinguishability."""
import csv
import sys
import numpy as np
from scipy.special import expit
from scipy.sparse.csgraph import shortest_path
from check_link_regime import rounds
from adaptive_geometry import lap, dimensions, span


def start(n, seed):
    rng = np.random.default_rng([n, seed])
    b = np.zeros((n,n), bool)
    d = np.zeros(n, int)
    for _ in range(20):
        for i,k in rounds(rng.permutation(n)):
            old = b[i,k].astype(int)
            p = expit(4.-(d[i]+d[k]-2*old))
            new = (rng.random(p.shape)<p).astype(int)
            b[i,k] = b[k,i] = new
            d[i] += new-old
            d[k] += new-old
    return b


def coefficients(b):
    d = np.maximum(1,b.sum(1))
    a = 1/d[:,None]
    return (a*np.log2(1+a.T/a)+a.T*np.log2(1+a/a.T))/2


def cost(b):
    x = b.astype(float)
    return (b*(1-coefficients(b)*(x@x))).sum()/2


def delta(adj, w, i,j,k,l):
    """Energy difference for replacing ij,kl with ik,jl (valid moves only)."""
    def reward(u,v):
        return sum(w[u,v]+w[u,t]+w[v,t] for t in adj[u] & adj[v])
    # New common neighbors must survive both deleted edges.
    def gain(u,v):
        return sum(w[u,v]+w[u,t]+w[v,t] for t in adj[u] & adj[v]
                   if t not in (i,j,k,l))
    return reward(i,j)+reward(k,l)-gain(i,k)-gain(j,l)


def evolve(b, beta, seed, sweeps=30):
    rng = np.random.default_rng(seed)
    adj = [set(np.flatnonzero(row).tolist()) for row in b]
    w = coefficients(b)
    edges = np.argwhere(np.triu(b,1)).tolist()
    m = len(edges)
    if m < 2:
        return b.copy(), 0
    accepted = 0
    for p,q,flip in rng.integers([m,m,2], size=(sweeps*m,3)):
        i,j = edges[p]
        k,l = edges[q]
        if flip:
            k,l = l,k
        if len({i,j,k,l}) < 4 or k in adj[i] or l in adj[j]:
            continue
        if rng.random() >= np.exp(min(0.,-beta*delta(adj,w,i,j,k,l))):
            continue
        for u,v in ((i,j),(k,l)):
            adj[u].remove(v)
            adj[v].remove(u)
        for u,v in ((i,k),(j,l)):
            adj[u].add(v)
            adj[v].add(u)
        edges[p], edges[q] = [i,k],[j,l]
        accepted += 1
    out = np.zeros_like(b)
    i,j = np.array(edges).T
    out[i,j] = out[j,i] = True
    return out, accepted


def measure(b):
    dist = shortest_path(b, directed=False, unweighted=True)
    balls = [(dist <= r).sum()/len(b) for r in (1,2,4,8)]
    inv = 1/np.sqrt(np.maximum(1,b.sum(1)))
    ev, v = np.linalg.eigh(b*np.outer(inv,inv))
    # Uniform average over starting vertices, no conditioning on survival.
    radii = []
    for t in (1,2,4,8):
        p = abs((v*np.exp(-1j*t*ev))@v.T)**2
        radii.append((p*np.where(np.isfinite(dist),dist,0)).sum()/len(b))
    levels = np.linalg.eigvalsh(lap(b.astype(float)))
    levels[abs(levels)<1e-10] = 0
    components = int((levels==0).sum())
    return [cost(b)/(b.sum()/2),components,np.isfinite(dist).sum(1).max()/len(b),
            *balls,*radii,span(dimensions(levels/b.sum(1).mean()))]


def experiment(out, sweeps=30):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("n seed beta moves cost components largest V1 V2 V4 V8 R1 R2 R4 R8 width4".split())
    for n in (64,128,256):
        for seed in range(6):
            b = start(n,seed)
            for beta in ((0,2,6,12) if sweeps==30 else (0,6,12)):
                graph, hits = evolve(b,beta,seed+100,sweeps)
                writer.writerow([n,seed,beta,hits]+[round(float(x),8) for x in measure(graph)])


if __name__ == '__main__':
    experiment(sys.stdout, 300 if "--long" in sys.argv else 30)
