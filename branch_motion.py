"""Finite-duration tests of the CP1 lower branch on periodic boxes."""
import csv
import numpy as np
from scipy.ndimage import gaussian_filter
from skyrme_motion import motion
from skyrme import functional,project
from shape_law import functional as nonlinear,average
from energy_law import response
from shape_law import charge
from branch_stability import prepare


def density(z,v,h,p=1.):
    # Share each bond and square equally among incident vertices.
    links = [(z.conj()*np.roll(z,-1,i)).sum(0) for i in (1,2,3)]
    e = 2*h**3*(abs(v)**2).sum(0)
    for i,l in enumerate(links):
        sq = abs(l)**2
        b = -h*np.log(sq)
        # Near vacuum, use the orthogonal component to avoid cancellation.
        small = sq>1-1e-9
        if small.any():
            a,c = z
            det = a*np.roll(c,-1,i)-c*np.roll(a,-1,i)
            b[small] = -h*np.log1p(-abs(det[small])**2)
        e += b+np.roll(b,1,i)
    area = np.zeros_like(e)
    for i,j in ((0,1),(1,2),(2,0)):
        a,b = links[i],links[j]
        f = np.angle(a*np.roll(b,-1,i)*(b*np.roll(a,-1,j)).conj())
        if p!=1:
            area += average(f*f,i,j)
            continue
        q = 2/h*f**2
        pair = q+np.roll(q,1,i)
        e += pair+np.roll(pair,1,j)
    if p!=1:
        e += h**3/8*response(64*area/h**4,p)
    return e


def impulse(z,h,fraction,seed,p=1.):
    if not fraction:
        return np.zeros_like(z)
    x,y,w = gaussian_filter(np.random.default_rng(seed).normal(size=(3,*z.shape[1:])),
                            (0,1/h,1/h,1/h),mode='wrap')
    a,b = z
    field = 1j*np.stack((w*a+(x-1j*y)*b,(x+1j*y)*a-w*b))
    e = density(z,np.zeros_like(z),h,p)
    v = project(z,field)*np.sqrt(np.maximum(0,e))
    return v*np.sqrt(fraction*e.sum()/(2*h**3*np.vdot(v,v).real))


def trace(z,dt,fraction,seed,duration=32,p=1.):
    n = z.shape[1]
    h = 16/n
    v = impulse(z,h,fraction,seed,p)
    ref = density(z,np.zeros_like(z),h,p)
    r = np.minimum(np.arange(n),n-np.arange(n))*h
    ball = np.fft.fftn(sum(x*x for x in np.ix_(r,r,r))<=4**2)
    drift = 0.
    force = functional if p==1 else lambda z,h:nonlinear(z,p,h)
    for t,u,w,(a,b,low,flux) in motion(z,v,dt,duration,h,force):
        e = a+b+2*h**3*np.vdot(w,w).real
        drift = max(drift,abs(e/(ref.sum()*(1+fraction))-1))
        if t%2==0:
            d = density(u,w,h,p)
            if not np.isclose(d.sum(),e,rtol=1e-10):
                raise ValueError('local energy sum mismatch')
            core = np.fft.ifftn(np.fft.fftn(d)*ball).real.max()/e
            corr = np.fft.ifftn(np.fft.fftn(d)*np.fft.fftn(ref).conj()).real
            similarity = corr.max()/(np.linalg.norm(d)*np.linalg.norm(ref))
            q,err = charge(u)
            yield n,dt,fraction,seed,t,e,drift,q,err,core,similarity,low,flux


HEADER = 'n dt fraction seed t energy max_drift q gauge_error core similarity min_overlap max_flux'
JOBS = [(32,.03125,f,s) for f,s in [(0.,0),(.01,8),(.05,8),(.05,19)]]
JOBS += [(32,.0625,.05,8),(24,.03125,.05,8)]


def save(fields):
    with open('docs/branch_motion.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(HEADER.split())
        for n,dt,frac,seed in JOBS:
            out.writerows(trace(fields[n],dt,frac,seed))
            f.flush()


if __name__=='__main__':
    save({n:prepare(n,1.,1) for n in (24,32)})
