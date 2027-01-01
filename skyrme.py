"""Static CP1 Faddeev-Skyrme extension, periodic geometric plaquette flux."""
import numpy as np
from scipy.optimize import minimize
from hopf import unit,texture,degree,helicity


def initial(n,r,q):
    a,b = unit(texture(n,r,int(np.sign(q))))
    return unit(np.stack([a,b**abs(q)])) if q else np.stack([a,b])


def project(z,v):
    return v-z*(z.conj()*v).sum(0)


def functional(z,kappa=4.,h=1.,grad=True,log=True):
    # Unit spinors. Complex gradient uses the real Euclidean inner product.
    adj = [np.roll(z,-1,i+1) for i in range(3)]
    links = [(z.conj()*v).sum(0) for v in adj]
    p = [abs(l)**2 for l in links]
    low = min(a.min() for a in p)
    if low<1e-14:
        raise ValueError('antipodal spins on a bond')
    e2 = 2*h*sum((-np.log(a) if log else 1-a).sum() for a in p)
    e4 = high = 0.
    curls = [np.zeros_like(p[0]) for _ in range(3)]
    for i,j in [(0,1),(1,2),(2,0)]:
        a,b = links[i],links[j]
        f = np.angle(a*np.roll(b,-1,i)*(b*np.roll(a,-1,j)).conj())
        e4 += 2*kappa/h*(f*f).sum()
        high = max(high,abs(f).max())
        curls[i] += f-np.roll(f,1,j)
        curls[j] += np.roll(f,1,i)-f
    stats = (e2,e4,low,high)
    if not grad:
        return stats
    g = np.zeros_like(z)
    for i,l in enumerate(links):
        w = (-4*h/(p[i] if log else 1)-4j*kappa/h*curls[i]/p[i])*l.conj()
        g += adj[i]*w+np.roll(z*w.conj(),1,i+1)
    return stats,project(z,g)


def relax(u,kappa=4.,h=1.,steps=250,log=True):
    def objective(x):
        v = x.view(complex).reshape(u.shape)
        z = unit(v)
        (e2,e4,_,_),g = functional(z,kappa,h,log=log)
        g /= np.sqrt((abs(v)**2).sum(0))
        return e2+e4,g.ravel().view(float)
    result = minimize(objective,np.ascontiguousarray(u).ravel().view(float),
                      jac=True,method='L-BFGS-B',
                      options=dict(maxiter=steps,ftol=1e-13,gtol=1e-7,maxcor=5))
    return unit(result.x.view(complex).reshape(u.shape)),result.nit


def report(z,kappa=4.,h=1.,log=True):
    (a,b,low,high),g = functional(z,kappa,h,log=log)
    return a,b,a+b,low,high,abs(g).max(),degree(z),degree(z,1),helicity(z)
