"""Axial trial sectors and rigid translation inertia in the CP1 extension."""
import csv
import numpy as np
from hopf import unit, spin, degree, helicity
from skyrme import functional, relax
from skyrme_gauge import smooth


def axial(n,q):
    x,y,z = np.ogrid[tuple(slice(-n/2+.5,n/2) for _ in range(3))]
    r = np.sqrt(x*x+y*y+z*z)
    t = np.minimum(1,2*r/n)
    f = -np.pi*(1-3*t*t+2*t**3)
    a = np.cos(f)+1j*x*np.sin(f)/r
    b = (y+1j*z)*np.sin(f)/r
    return unit(np.stack([a,abs(b)**2*np.exp(1j*q*np.angle(b))]))


def inertia(z,h):
    n = spin(z)
    def derivative(i):
        return (8*(np.roll(n,-1,i)-np.roll(n,1,i))
                -np.roll(n,-2,i)+np.roll(n,2,i))/(12*h)
    d = np.array([derivative(i).ravel() for i in range(3)])
    return h**3*(d@d.T)


def stats(z,h):
    (a,b,low,high),g = functional(z,h=h)
    lift,err = smooth(z)
    m = np.linalg.eigvalsh(inertia(z,h))
    return (a,b,a+b,low,high,abs(g).max(),degree(lift) if err<1e-8 else '',
            degree(lift,1) if err<1e-8 else '',helicity(z),
            err,*m,m.mean())


def scan(n,h,charges,blocks):
    for q in charges:
        z = axial(n,q)
        i = 0
        yield (n,h,q,i,*stats(z,h))
        for _ in range(blocks):
            z,steps = relax(z,h=h,steps=200)
            i += steps
            row = stats(z,h)
            yield (n,h,q,i,*row)
            if row[5]<1e-4:
                break


def save(name,rows):
    with open('docs/'+name+'.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n h q iterations E2 E4 E min_overlap max_flux gradient degree0 degree1 helicity gauge_error M1 M2 M3 mean_M'.split())
        for row in rows:
            out.writerow(row)
            f.flush()


if __name__ == '__main__':
    save('charge_scan',scan(32,1,range(1,9),3))
