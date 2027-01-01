"""Refined dynamical checks for charge one and two."""
import csv
import numpy as np
from skyrme import initial,relax,helicity,degree
from skyrme_motion import kick,motion
from skyrme_gauge import smooth


def check(q,fraction,dt):
    h = .75
    z = initial(32,11/h,q)
    for _ in range(q):
        z,_ = relax(z,h=h,steps=300)
    v = kick(z,fraction,42,h)
    drift = 0.
    for t,u,v,(a,b,low,high) in motion(z,v,dt,64,h):
        e = a+b+2*h**3*(abs(v)**2).sum()
        if t==0:
            e0 = e
        drift = max(drift,abs(e/e0-1))
        if t%8==0:
            w,err = smooth(u)
            fit = (abs((z.conj()*u).sum(0))**2).mean()
            yield q,fraction,dt,t,drift,degree(w),degree(w,1),helicity(u),err,fit


if __name__ == '__main__':
    with open('docs/skyrme_refine.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('q fraction dt t max_drift degree0 degree1 helicity gauge_error mean_fidelity'.split())
        for q in (1,2):
            out.writerows(check(q,.5,.0625))
            f.flush()
