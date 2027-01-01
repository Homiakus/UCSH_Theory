"""Planar pulse propagation in unmodified, staggered DNLS."""
import csv
import sys
import numpy as np
from saturable import evolve
from collective import alpha


def pulse(dt,n=512,duration=512):
    rho = 1/512
    x,y,z = np.indices((n,2,2))
    carrier = (-1.)**(x+y+z)
    u = np.sqrt(rho)*carrier*(1+1e-5*np.exp(-.5*((x-n//2)/8)**2))
    for t,v in evolve(u,30,100,dt,duration):
        if t%128:
            continue
        a = ((abs(v)**2/rho-1)/2e-5).mean(axis=(1,2))
        half = a[n//2:]
        yield dt,t,np.sqrt(alpha(rho)/6)*t,half.argmax(),half.max(),half[0]


if __name__ == '__main__':
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('dt t acoustic_distance peak_distance peak center'.split())
    for dt in (.2,.1):
        out.writerows(pulse(dt))
