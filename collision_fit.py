"""Measure outgoing lobes independently, sharing both boundary planes."""
import csv
import sys
import numpy as np
from saturable import prepare, stationary, evolve, shift_fit


def lobes(z,u):
    n = len(z)
    weights = np.zeros(n)
    weights[n//2+1:] = 1
    weights[[0,n//2]] = .5
    for w in (1-weights,weights):
        part = z*np.sqrt(w[:,None,None])
        yield (abs(part)**2).sum()/(abs(z)**2).sum(),*shift_fit(u,part)


def collision(dt,angle):
    u,_,_ = stationary((48,24,24),30,100)
    z = prepare(u,4,angle)
    for _,v in evolve(z,30,100,dt,144):
        pass
    left,right = lobes(v,u)
    return (dt,angle,*left,*right)


if __name__ == '__main__':
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('dt angle left_fraction left_shift left_fit right_fraction right_shift right_fit'.split())
    for dt in (.4,.2):
        for angle in (0,np.pi/2,np.pi):
            out.writerow(collision(dt,angle))
