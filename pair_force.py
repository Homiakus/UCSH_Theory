"""Stationary-mode pair on a periodic lattice, without external forces."""
import csv
import numpy as np
from saturable import stationary, energy, evolve, kinetic, response


def pair(u,r,phi):
    a = np.roll(u,-(r//2),0)
    b = np.roll(u,r-r//2,0)
    z = a+np.exp(1j*phi)*b
    return z*np.sqrt(2/(abs(z)**2).sum())


def distance(n,r):
    x = np.arange(n)-n//2-(r%2)/2
    return np.minimum(abs(x),n-abs(x))[:,None,None]


def accel(z,r):
    # Second derivative of the absolute first moment per packet.
    p = abs(z)**2
    h = kinetic(z)-response(p,30,100)*z
    v = -1j*h
    dp = 2*(z.conj()*v).real
    a = -1j*(kinetic(v)-response(p,30,100)*v-30*dp*z/(1+100*p)**2)
    return (distance(len(z),r)*(abs(v)**2+(z.conj()*a).real)).sum()


def scan(u,phi):
    e = 2*energy(u,30,100)
    mass = 3/(u*np.roll(u,1,0)).sum()
    pot = {r:energy(pair(u,r,phi),30,100)-e for r in range(1,28)}
    for r in range(2,27):
        force = (pot[r-1]-pot[r+1])/2
        yield (*u.shape[:2],phi,r,pot[r],force,mass*accel(pair(u,r,phi),r),r*r*force)


def trace(u,r,phi,dt,duration):
    z = pair(u,r,phi)
    x = distance(len(u),r)
    e = energy(z,30,100)
    mass = 3/(u*np.roll(u,1,0)).sum()
    initial = (abs(z)**2*x).sum()/2
    for t,v in evolve(z,30,100,dt,duration):
        if t not in (0,1,4,12) and t%24:
            continue
        p = abs(v)**2
        d = (p*x).sum()/2
        line = p.sum(axis=(1,2))
        m = len(u)//2
        right = (line[m+1:].sum()+.5*(line[m]+line[0]))/2
        peaks = (line>np.roll(line,1)) & (line>=np.roll(line,-1)) & (line>.2*line.max())
        yield (r,phi,dt,t,2*d,2*mass*(d-initial)/t**2 if t else '',
               right,line[m]/line.max(),peaks.sum(),energy(v,30,100)-e,p.sum()-2)


if __name__ == '__main__':
    with open('docs/pair_force.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('length width phase r potential force mass_accel r2_force'.split())
        for shape in [(96,24,24),(64,16,16)]:
            u,mu,err = stationary(shape,30,100)
            for phase in np.arange(5)*np.pi/4:
                out.writerows(scan(u,phase))
    with open('docs/pair_trace.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('r phase dt t spread force_T right middle peaks drift norm_error'.split())
        for r in (8,12,16):
            for phase in (0,np.pi/2,np.pi):
                for dt in (.5,.25):
                    out.writerows(trace(u,r,phase,dt,240))
                    f.flush()
