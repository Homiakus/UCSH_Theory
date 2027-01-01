"""Reconstruct the static CP1 energy using only two-state fidelities."""
import csv
import numpy as np
from itertools import combinations
from skyrme import functional,unit
from charge_scan import axial


def fidelity(a,b):
    return abs((a.conj()*b).sum(0))**2


def square(f):
    # Lexicographic order 01, 02, 03, 12, 13, 23
    a,b,c,d,e,g = [2*x-1 for x in f]
    real = (1+a+b+c+d+e+g+a*g-b*e+c*d)/8
    mag = np.sqrt(f[0]*f[3]*f[5]*f[2])
    if np.min(mag)<=1e-14:
        raise ValueError('zero overlap on a boundary edge')
    return np.arccos(np.clip(real/mag,-1,1))**2


def reconstruct(z,h=1.,kappa=4.):
    adj = [np.roll(z,-1,i) for i in (1,2,3)]
    e2 = -2*h*sum(np.log(fidelity(z,v)).sum() for v in adj)
    e4 = 0.
    for i,j in [(0,1),(1,2),(2,0)]:
        corners = [z,adj[i],np.roll(adj[i],-1,j+1),adj[j]]
        e4 += 2*kappa/h*square([fidelity(a,b) for a,b in combinations(corners,2)]).sum()
    return e2,e4


if __name__ == '__main__':
    with open('docs/fidelity_energy.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('q E2 E4 reconstructed2 reconstructed4 error phase_error'.split())
        for q in range(1,9):
            u = axial(32,q)
            a,b = functional(u,grad=False)[:2]
            c,d = reconstruct(u)
            v = u*np.exp(1j*np.random.default_rng(q).uniform(-np.pi,np.pi,u.shape[1:]))
            out.writerow((q,a,b,c,d,abs(d-b),abs(sum(reconstruct(v))-a-b)))
