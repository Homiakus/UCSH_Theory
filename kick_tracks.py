"""Probe the largest spontaneous peak at t=120 with periodic phase gradients."""
import csv
import sys
import numpy as np
from self_trapping import frames


def kicks(n, seed, dt):
    z = 1+.001*np.random.default_rng(seed).standard_normal((n,)*3)
    z /= np.linalg.norm(z)
    g = z.size/4
    for _, u, p, _ in frames(z,g,dt,120):
        pass
    site = np.unravel_index(p.argmax(),p.shape)
    x = np.indices(p.shape)[0]
    for sign in (0,-1,1):
        v = u*np.exp(1j*sign*np.pi*x/2)
        minimum = p[site]
        ahead = ((site[0]+(sign or 1))%n, *site[1:])
        maximum = 0
        for t, _, q, _ in frames(v,g,dt,30):
            minimum = min(minimum,q[site])
            maximum = max(maximum,q[ahead])
        yield (n,seed,dt,sign,p.argmax(),p[site]*p.size,minimum*p.size,
               maximum*p.size,q[site]*p.size)


if __name__ == '__main__':
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('side seed dt sign site initial_ratio min_ratio neighbor_max_ratio final_ratio'.split())
    for n in (4,8):
        for seed in range(3):
            for dt in (.02,.01):
                out.writerows(kicks(n,seed,dt))
