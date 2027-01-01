"""Reproducible profile and perturbation tests."""
import csv
from itertools import product
import numpy as np
from hopf import texture, unit, degree, helicity, excess, density, evolve_pair, RHO


def diagnose(u):
    v = unit(u)
    low = min((v.conj()*np.roll(v,d,axis=(1,2,3))).real.sum(0).min()
              for d in product((0,1),repeat=3) if any(d))
    return (degree(u),degree(u,1),helicity(u),low,density(u).min()/RHO,excess(u))


def dynamic(n,m,dt,sigma,seed=42):
    u = texture(n,n/2-1,m)
    if sigma:
        rng = np.random.default_rng(seed)
        u = np.sqrt(RHO)*unit(u+sigma*np.sqrt(RHO/2)*(rng.normal(size=u.shape)
                                                    +1j*rng.normal(size=u.shape)))
    e0 = excess(u)
    norms = (abs(u)**2).sum((1,2,3))
    for t,v in evolve_pair(u,dt,96):
        if t%8:
            continue
        row = diagnose(v)
        yield (n,m,dt,sigma,seed,t,*row,row[-1]-e0,
               abs((abs(v)**2).sum((1,2,3))-norms).max())


if __name__ == '__main__':
    with open('docs/hopf_static.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n radius m degree0 degree1 helicity min_dot min_density energy'.split())
        for n,r in [(24,11),(32,15),(48,23),(64,31),(48,8),(48,12),(48,16)]:
            for m in (-2,-1,0,1,2):
                out.writerow((n,r,m,*diagnose(texture(n,r,m))))
            f.flush()
    with open('docs/hopf_dynamic.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n m dt sigma seed t degree0 degree1 helicity min_dot min_density energy drift norm_error'.split())
        for n,m,dt,sigma,seed in [(32,1,.5,0,42),(32,1,.25,0,42),(32,-1,.5,0,42),
                                  (32,2,.5,0,42),(32,1,.5,.1,42),(32,1,.5,.3,42),
                                  (32,1,.5,.3,43),(48,1,.5,0,42)]:
            out.writerows(dynamic(n,m,dt,sigma,seed))
            f.flush()
