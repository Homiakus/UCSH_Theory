"""Constrained wave dynamics on CP1. Horizontal velocity and geodesic split."""
import csv
from skyrme_gauge import smooth
import numpy as np
from scipy.ndimage import gaussian_filter
from skyrme import initial, relax, functional, project, degree, helicity


def kick(z,fraction,seed,h=1.):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)
    v = gaussian_filter(v,(0,1.5/h,1.5/h,1.5/h),mode='wrap')
    weight = sum(1-abs((z.conj()*np.roll(z,1,i)).sum(0))**2 for i in (1,2,3))
    v = project(z,v)*np.sqrt(np.maximum(weight,0))
    e = sum(functional(z,h=h,grad=False)[:2])
    return v*np.sqrt(fraction*e/(2*h**3*(abs(v)**2).sum()))


def motion(z,v,dt,duration,h=1.,force=functional):
    stats,g = force(z,h=h)
    for i in range(round(duration/dt)+1):
        yield dt*i,z,v,stats
        u = v-dt*g/(8*h**3)
        w = np.sqrt((abs(u)**2).sum(0))
        c = np.cos(w*dt)
        s = dt*np.sinc(w*dt/np.pi)
        z,v = c*z+s*u,c*u-w*w*s*z
        stats,g = force(z,h=h)
        v -= dt*g/(8*h**3)


def experiment(z,fraction,seed,dt,duration):
    v = kick(z,fraction,seed)
    low,high,drift = 1.,0.,0.
    for t,u,v,stats in motion(z,v,dt,duration):
        a,b,l,f = stats
        energy = a+b+2*(abs(v)**2).sum()
        if t==0:
            e0 = energy
        low,high = min(low,l),max(high,f)
        drift = max(drift,abs(energy/e0-1))
        if t%8==0:
            lift,err = smooth(u)
            yield (fraction,seed,dt,t,energy,drift,low,high,degree(u),degree(u,1),helicity(u),degree(lift),degree(lift,1),err)


if __name__ == '__main__':
    z,_ = relax(initial(24,11,1),steps=300)
    with open('docs/skyrme_motion.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('fraction seed dt t energy max_drift min_overlap max_flux degree0 degree1 helicity smooth0 smooth1 gauge_error'.split())
        for frac,seed,dt,T in [(0,42,.125,128),(.1,42,.125,128),(.5,42,.125,128),
                               (.5,42,.0625,128),(.5,43,.125,128),(1,42,.0625,64)]:
            out.writerows(experiment(z,frac,seed,dt,T))
            f.flush()
