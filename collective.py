"""Linear modes of saturable DNLS and a separate local scalar-field control."""
import csv
import numpy as np
from numpy.polynomial.legendre import leggauss
from saturable import stationary, evolve


def alpha(rho):
    return 60*rho/(1+100*rho)**2


def mode(n,rho,sign,duration=40):
    # Exact invariant subspace: envelope varies along x only.
    shape = (n,2,2)
    x,y,z = np.indices(shape)
    pattern = np.cos(2*np.pi*x/n)
    carrier = np.ones(shape) if sign == 1 else (-1.)**(x+y+z)
    initial = np.sqrt(rho)*carrier*(1+1e-6*pattern)
    eps = (1-np.cos(2*np.pi/n))/3
    w2 = eps*(eps-sign*alpha(rho))
    pred = np.cos(np.sqrt(complex(w2))*duration).real
    for _,v in evolve(initial,30,100,.05,duration):
        pass
    observed = ((abs(v)**2/rho-1)*pattern).mean()/1e-6
    return n,rho,sign,eps,w2,pred,observed


def green(radii,mass=0,order=160):
    # Exact axial Fourier integral, transverse quadrature in the infinite lattice.
    t,w = leggauss(order)
    # Fold the square into two triangles and map (x,y)=(pi*u,pi*u*v).
    u = (t[:,None]+1)/2
    v = (t[None,:]+1)/2
    a = 2*(np.sin(np.pi*u/2)**2+np.sin(np.pi*u*v/2)**2)
    h = 2*np.arcsinh(np.sqrt(mass**2/4+a/2))
    weights = w[:,None]*w[None,:]*u/(4*np.sinh(h))
    return np.array([(weights*np.exp(-r*h)).sum() for r in radii])


def body(q):
    u,mu,err = stationary((32,24,24),30*q,100*q)
    c = (u*np.roll(u,1,0)).sum()/3
    return q*u*u,mu,err,q/c


def transform(p,n):
    a = np.zeros((n,n,n))
    a[:p.shape[0],:p.shape[1],:p.shape[2]] = p
    return np.fft.rfftn(a)


def kernel(n):
    k = 2-2*np.cos(2*np.pi*np.fft.fftfreq(n))
    d = k[:,None,None]+k[None,:,None]+k[None,None,:n//2+1]
    d[0,0,0] = np.inf
    return 1/d


def bodies(n,charges):
    g = kernel(n)
    source = transform(body(1)[0],n)*g
    field = np.fft.irfftn(source)
    for q in charges:
        p,mu,err,m = body(q)
        cross = source*transform(p,n).conj()
        potential = -np.fft.irfftn(cross)[:,0,0]
        for r in (12,16,20,24):
            force = (potential[r-1]-potential[r+1])/2
            # Difference of initial center accelerations with and without source.
            phi = np.roll(field,-r,0)[:p.shape[0],:p.shape[1],:p.shape[2]]
            links = np.sqrt(p[:-1]*p[1:])
            a = (links*np.diff(phi,axis=0)).sum()/(3*q)
            yield n,q,mu,err,m,q/m,r,potential[r],force,force/m,a


def write(name,header,rows):
    with open('docs/'+name+'.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(header.split())
        out.writerows(rows)


if __name__ == '__main__':
    write('collective_modes','n rho sign epsilon omega2 prediction observed',
          (mode(n,1/512,s) for n in (8,16,32,64,128) for s in (1,-1)))
    rows = []
    r = np.arange(66)
    for mass in (0,np.sqrt(6*alpha(1/512))):
        for order in (96,160):
            v = green(r,mass,order)
            for i in (2,4,8,12,16,24,32,48,64):
                f = (v[i-1]-v[i+1])/2
                rows.append((mass,order,i,v[i],f,4*np.pi*i*v[i],4*np.pi*i*i*f))
    write('collective_range','mass order r G abs_force scaled_G scaled_F',rows)
    write('collective_bodies','n charge mu residual inertia ratio r potential force rigid_accel link_accel',
          (row for n in (96,128) for row in bodies(n,(.9,1,1.5,2,4,8))))
