"""Finite-size scan of local information cost vs global fragmentation penalty."""
import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from information_locality import start, coefficients, cost, delta
from adaptive_geometry import lap, dimensions, span
from scale_geometry import common_window


def components(adj):
    unseen = set(range(len(adj)))
    count = 0
    while unseen:
        count += 1
        stack = [unseen.pop()]
        while stack:
            for v in adj[stack.pop()]:
                if v in unseen:
                    unseen.remove(v)
                    stack.append(v)
    return count


def switch(adj, i, j, k, l):
    for u,v in ((i,j),(k,l)):
        adj[u].remove(v)
        adj[v].remove(u)
    for u,v in ((i,k),(j,l)):
        adj[u].add(v)
        adj[v].add(u)


def chain(b, beta, gamma, seed, checkpoints=(30,150,300)):
    if gamma < 0:
        raise ValueError("use nonnegative penalty")
    rng = np.random.default_rng(seed)
    adj = [set(np.flatnonzero(row).tolist()) for row in b]
    w = coefficients(b)
    edges = np.argwhere(np.triu(b,1)).tolist()
    m = len(edges)
    if m < 2:
        raise ValueError("need at least two edges")
    c = components(adj)
    accepted = 0
    proposals = rng.integers([m,m,2], size=(max(checkpoints)*m,3))
    for step,(p,q,flip) in enumerate(proposals,1):
        i,j = edges[p]
        k,l = edges[q]
        if flip:
            k,l = l,k
        if len({i,j,k,l}) == 4 and k not in adj[i] and l not in adj[j]:
            budget = -math.log(max(rng.random(), 1e-300))-beta*delta(adj,w,i,j,k,l)
            # One switch changes the component count by at most one.
            if budget > (0 if c == 1 and gamma else -gamma):
                switch(adj,i,j,k,l)
                after = components(adj) if gamma else c
                if budget > gamma*(after-c):
                    c = after
                    edges[p],edges[q] = [i,k],[j,l]
                    accepted += 1
                else:
                    switch(adj,i,k,j,l)
        if step % m == 0 and step//m in checkpoints:
            out = np.zeros_like(b)
            u,v = np.array(edges).T
            out[u,v] = out[v,u] = True
            yield step//m, out, accepted


def trial(params):
    n,seed,beta,gamma,history = params
    b = start(n,seed)
    if history == 'pre':
        _,b,_ = next(chain(b,beta,0,seed+100,(300,)))
    initial = components([set(np.flatnonzero(r)) for r in b])
    results = []
    for t,x,hits in chain(b,beta,gamma,seed+(100 if history=="direct" else 200)):
        ev = np.linalg.eigvalsh(lap(x.astype(float)))
        ev[abs(ev)<1e-10] = 0
        d = dimensions(ev/x.sum(1).mean())
        width,center = common_window([d])
        vals = [cost(x)/(x.sum()/2),ev[1],d.max(),span(d),width,center]
        results.append(([*params,initial,t,hits,int((ev==0).sum())]+
                        [round(float(z),9) for z in vals], d))
    return results


def experiment(out, workers=1):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("n seed beta gamma history initial sweep accepted components cost gap peak width4 width_any center common_width common_center".split())
    params = [(n,s,b,g,h) for h in ('direct','pre') for b in (3,6,9)
              for g in (0,3,9,27) if h=='direct' or (b>=6 and g>=9)
              for s in range(5) for n in (32,64,128)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = iter(pool.map(trial,params))
        for _ in range(len(params)//3):
            group = [next(records) for _ in range(3)]
            widths = [common_window([r[t][1] for r in group]) for t in range(3)]
            for run in group:
                for (row,_), (width,center) in zip(run,widths):
                    writer.writerow(row+[width,round(float(center),9)])


if __name__ == '__main__':
    experiment(sys.stdout, int(sys.argv[1]) if len(sys.argv)>1 else 1)
