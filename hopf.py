"""Two complex components, Hopf map and two independent charge diagnostics."""
from itertools import permutations
import numpy as np
from acoustic import RHO
from saturable import kinetic, response


def texture(n,radius,m):
    if not 0 < radius <= n/2:
        raise ValueError('texture must fit inside the box')
    x,y,z = np.ogrid[tuple(slice(-.5*n+.5,.5*n) for _ in range(3))]
    r = np.sqrt(x*x+y*y+z*z)
    f = -m*np.pi*(1-np.sin(np.pi/2*np.minimum(1,r/radius)))
    b = np.sin(f)/np.where(r>0,r,1)
    return np.sqrt(RHO)*np.stack([np.cos(f)+1j*x*b,(y+1j*z)*b])


def density(u):
    return (abs(u)**2).sum(axis=0)


def unit(u):
    p = density(u)
    if p.min()<=0:
        raise ValueError('undefined spinor at zero density')
    return u/np.sqrt(p)


def spin(u):
    a,b = unit(u)
    z = 2*a.conj()*b
    return np.stack((z.real,z.imag,abs(a)**2-abs(b)**2),axis=-1)


def degree(u,seed=0):
    """Count oriented preimages in a periodic Freudenthal triangulation."""
    a,b = unit(u)
    v = np.stack((a.real,a.imag,b.real,b.imag),axis=-1)
    target = np.random.default_rng(seed).normal(size=4)
    target /= np.linalg.norm(target)
    basis = np.linalg.qr(target[:,None],mode='complete')[0][:,1:]
    y = v@basis
    total = 0
    for i,j,k in permutations(range(3)):
        step = [(0,)*3,tuple(np.eye(3,dtype=int)[i]),
                tuple(1-np.eye(3,dtype=int)[k]),(1,)*3]
        # Only tetrahedra straddling all three projected coordinate planes.
        lo,hi = y.copy(),y.copy()
        for d in step[1:]:
            w = np.roll(y,tuple(-s for s in d),axis=(0,1,2))
            np.minimum(lo,w,out=lo)
            np.maximum(hi,w,out=hi)
        idx = np.argwhere(((lo<=0)&(hi>=0)).all(axis=-1))
        if not len(idx):
            continue
        mat = np.stack([v[tuple(((idx+d)%v.shape[0]).T)] for d in step],axis=2)
        det = np.linalg.det(mat)
        ok = abs(det)>1e-14
        coeff = np.linalg.solve(mat[ok],np.broadcast_to(target[:,None],(ok.sum(),4,1)))
        inside = (coeff[:,:,0]>0).all(axis=1)
        total += (1 if j==(i+1)%3 else -1)*np.sign(det[ok][inside]).sum()
    return int(total)


def helicity(u):
    """Spin-only estimate of integral A.curl(A)/(4*pi^2), periodic Coulomb gauge."""
    s = spin(u)
    def derivative(i):
        return (8*(np.roll(s,-1,i)-np.roll(s,1,i))
                -np.roll(s,-2,i)+np.roll(s,2,i))/12
    d = [derivative(i) for i in range(3)]
    b = np.stack([.5*(s*np.cross(d[(i+1)%3],d[(i+2)%3])).sum(-1)
                  for i in range(3)],axis=-1)
    n = len(s)
    k = np.stack(np.meshgrid(*([2*np.pi*np.fft.fftfreq(n)]*3),indexing='ij'),axis=-1)
    k2 = (k*k).sum(-1)
    k2[0,0,0] = np.inf
    h = np.fft.fftn(b,axes=(0,1,2))
    a = 1j*np.cross(k,h)/k2[...,None]
    return (a*h.conj()).real.sum()/(n**3*4*np.pi**2)


def excess(u):
    p = density(u)
    kin = sum((z.conj()*kinetic(z)).real.sum() for z in u)
    w = lambda x: 30*(100*x-np.log1p(100*x))/100**2
    return kin+(w(p)-w(RHO)-response(RHO,30,100)*(p-RHO)).sum()


def evolve_pair(u,dt,duration,spacing=1):
    n = u.shape[1]
    k = 1-np.cos(2*np.pi*np.fft.fftfreq(n))
    phase = np.exp(1j*dt*(k[:,None,None]+k[None,:,None]+k[None,None,:])/(3*spacing**2))
    axes = (1,2,3)
    for i in range(round(duration/dt)+1):
        yield i*dt,u
        v = u*np.exp(.5j*dt*response(density(u),30,100))
        v = np.fft.ifftn(np.fft.fftn(v,axes=axes)*phase,axes=axes)
        u = v*np.exp(.5j*dt*response(density(v),30,100))
