"""Trefoil initial phase and Fox 3-colouring diagnostic on a resolved polygon."""
import numpy as np
from rings import coordinates, relax, loops


def trefoil(n,scale=7):
    x,y,z = coordinates(n)
    r = np.sqrt(x*x+y*y+z*z)
    t = np.clip((n/2-1-r)/5,0,1)
    angle = 2*np.arctan(scale/r)*t*t*(3-2*t)
    a = np.sin(angle)*(x+1j*y)/r
    b = np.cos(angle)+1j*np.sin(angle)*z/r
    f = a*a+b**3
    return f/abs(f)


def polygon(u):
    g = loops(u,True)
    if not g or any(len(v)!=2 for v in g.values()):
        return None
    path = [next(iter(g))]
    prev = None
    while True:
        v = next(x for x in g[path[-1]] if x!=prev)
        if v==path[0]:
            break
        prev = path[-1]
        path.append(v)
    p = np.array(path)
    if len(p)!=len(g) or np.max(abs(p-np.roll(p,1,0)))>1:
        return None
    return p


def nullity(m):
    a = m.copy()%3
    rank = 0
    for col in range(len(a)):
        pivots = np.flatnonzero(a[rank:,col])
        if not len(pivots):
            continue
        i = rank+pivots[0]
        a[[rank,i]] = a[[i,rank]]
        a[rank] = a[rank]*a[rank,col]%3
        v = a[:,col].copy()
        v[rank] = 0
        a = (a-v[:,None]*a[rank])%3
        rank += 1
    return len(a)-rank


def fox(p,seed):
    # Project onto a generic plane. Sort crossings along the under-strand.
    rot,_ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3,3)))
    x = p@rot
    d = np.roll(x,-1,0)-x
    events = []
    for i,j in zip(*np.triu_indices(len(p),2)):
        if i==0 and j==len(p)-1:
            continue
        a,b = d[i],d[j]
        det = b[0]*a[1]-a[0]*b[1]
        if abs(det)<1e-10:
            continue
        v = x[j]-x[i]
        t = (b[0]*v[1]-v[0]*b[1])/det
        s = (a[0]*v[1]-v[0]*a[1])/det
        if 0<t<1 and 0<s<1:
            events.append((i+t,j+s) if x[i,2]+t*a[2]<x[j,2]+s*b[2] else (j+s,i+t))
    if not events:
        return 1
    under,over = np.array(sorted(events)).T
    m = np.zeros((len(under),len(under)),dtype=int)
    for i,j in enumerate(np.searchsorted(under,over)):
        m[i,i] += 1
        m[i,i-1] += 1
        m[i,j-1] -= 2
    return nullity(m)


def evolution(n,dt):
    from saturable import evolve,energy
    u = relax(trefoil(n),floor=1e-5)
    carrier = (-1.)**np.indices(u.shape).sum(axis=0)
    z = u*carrier
    e0 = energy(z,30,100)
    for t,v in evolve(z,30,100,dt,144):
        if t%12:
            continue
        w = v*carrier
        parts,bad = loops(w)
        p = polygon(w)
        dims = [fox(p,i) for i in range(3)] if p is not None else ['']*3
        yield n,dt,t,len(parts),bad,sum(row[0] for row in parts),*dims,energy(v,30,100)-e0


if __name__ == '__main__':
    from acoustic import save
    save('ring_knot','n dt t count ambiguous nodes fox0 fox1 fox2 drift',
         (row for n,dt in [(48,.5),(48,.25),(40,.5)] for row in evolution(n,dt)))
