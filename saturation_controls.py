"""Matched inputs, perturbations and a longer transport window."""
import csv
import sys
import numpy as np
from saturable import stationary, energy, evolve, shift_fit


def control(n,g,s,noise,dt,duration):
    u,_,_ = stationary((n,24,24),30,100)
    x = (np.arange(n)-n//2)[:,None,None]
    z = u*np.exp(1j*np.pi*x/6)
    if noise:
        rng = np.random.default_rng(42)
        z *= 1+noise*(rng.normal(size=z.shape)+1j*rng.normal(size=z.shape))
        z /= np.sqrt((abs(z)**2).sum())
    e0 = energy(z,g,s)
    for t,v in evolve(z,g,s,dt,duration):
        if not np.isclose(t%24,0):
            continue
        p = abs(v)**2
        shift,fit = shift_fit(u,v)
        dx = np.angle((p*np.exp(2j*np.pi*x/n)).sum())*n/(2*np.pi)
        yield n,g,s,noise,dt,t,dx,shift,fit,p.max()/u.max()**2,energy(v,g,s)-e0,p.sum()-1


if __name__ == '__main__':
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('nx g s noise dt t center shift fit peak_ratio drift norm_error'.split())
    for g,s,noise,dt in [(7,0,0,.1),(30,0,0,.025),(30,0,0,.0125),(30,100,.05,.2)]:
        out.writerows(control(48,g,s,noise,dt,144))
    out.writerows(control(96,30,100,0,.3,288))
