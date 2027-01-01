"""Periodic vortex array in the staggered envelope, without applied potential."""
import numpy as np
from acoustic import RHO, save
from saturable import response, kinetic, energy, evolve


def array(n,steps=6000):
    if n%4:
        raise ValueError('period must be divisible by four')
    a = np.broadcast_to(np.sin(2*np.pi*(np.arange(n)[:,None]-.5)/n),(n,n)).copy()
    a *= np.sqrt(RHO)
    mu = response(RHO,30,100)
    for i in range(steps+1):
        u = a+1j*a.T
        h = sum(2*u-np.roll(u,1,j)-np.roll(u,-1,j) for j in (0,1))/6
        h += (response(abs(u)**2,30,100)-mu)*u
        err = abs(h).max()
        if err<1e-12 or i==steps:
            return u,err
        a -= h.real
        a = (a-np.roll(a,n//2,0))/2
        a = (a+np.roll(a,n//2,1))/2
        a = (a-np.roll(a[::-1],2,0))/2
        a = (a+np.roll(a[:,::-1],2,1))/2


def winding(z):
    x,y = [np.angle(z.conj()*np.roll(z,-1,j)) for j in (0,1)]
    return np.rint((x+np.roll(y,-1,0)-np.roll(x,-1,1)-y)/(2*np.pi)).astype(int)


def angular(u,r):
    n = len(u)
    x,y = np.meshgrid(*([((np.arange(n)+n//2-1)%n-n//2+.5)]*2),indexing='ij')
    inside = x*x+y*y<=r*r
    j = [-(u.conj()*np.roll(u,-1,i)).imag/3 for i in (0,1)]
    moment = (x*(j[1]+np.roll(j[1],1,1))-y*(j[0]+np.roll(j[0],1,0)))/2
    return moment[inside].sum()/(abs(u[inside])**2).sum()


def simulate(u,nz,seed,dt,duration,noise=.02):
    n = len(u)
    shape = n,n,nz
    rng = np.random.default_rng(seed)
    z = u[:,:,None]*(1+noise*(rng.normal(size=shape)+1j*rng.normal(size=shape)))
    carrier = (-1.)**np.indices(shape).sum(axis=0)
    norm = (abs(z)**2).sum()
    e0 = energy(carrier*z,30,100)
    for t,field in evolve(carrier*z,30,100,dt,duration):
        if t%24==0:
            z = carrier*field
            w = winding(z)
            counts = abs(w).sum(axis=(0,1))
            a,b,_ = np.nonzero(w)
            d = np.hypot(*(np.minimum(q%(n//2),n//2-q%(n//2)) for q in (a,b)))
            fit = (abs(z)*abs(u[:,:,None])).sum()**2/((abs(z)**2).sum()*nz*(abs(u)**2).sum())
            yield (n,nz,seed,dt,noise,t,counts.min(),counts.max(),d.max(initial=0),
                   fit,energy(field,30,100)-e0,(abs(z)**2).sum()-norm)


if __name__ == '__main__':
    rows = []
    for n in (32,48,64):
        u,err = array(n)
        for r in (3,5,7):
            rows.append((n,err,r,winding(u)[0,0],abs(winding(u)).sum(),
                         abs(u).min()**2,abs(u).max()**2,angular(u,r)))
    save('vortex_static','n residual radius winding count pmin pmax moment',rows)
    u,_ = array(48)
    save('vortex_3d','n nz seed dt noise t min_count max_count displacement fit drift norm_error',
         (row for nz,seed,dt in [(12,0,.4),(12,0,.2),(12,1,.4),(24,0,.4)]
          for row in simulate(u,nz,seed,dt,360)))
