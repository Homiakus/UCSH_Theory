"""Continuation of the lower branch and tangent-space stability tests."""
import csv
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator,eigsh
from shape_hessian import deform,frame,hessian
from shape_law import unit,solve,functional,charge,radius
from shape_modes import lowest


def refine(z,p,h):
    def obj(x):
        v = x.view(complex).reshape(z.shape)
        (a,b,_,_),g = functional(unit(v),p,h)
        return a+b,(g/np.linalg.norm(v,axis=0)).ravel().view(float)
    for _ in range(3):
        r = minimize(obj,np.ascontiguousarray(z).ravel().view(float),jac=True,method='L-BFGS-B',
                     options=dict(maxiter=500,ftol=1e-15,gtol=1e-9,maxcor=12))
        z = unit(r.x.view(complex).reshape(z.shape))
        if abs(functional(z,p,h)[1]).max()<1e-6:
            break
    return z


def prepare(n,p,sign,base=None):
    if base is None:
        z = solve((n,16,p,0.),True)
        t = lowest(z,p,16/n)[0]
    else:
        z,t = base
    start = deform(z,t,.05*sign/abs(t).max())
    lower = solve((n,16,p,0.),True,start=start)
    return refine(lower,p,16/n)


CASES = [(24,1.,1),(32,1.,1),(32,1.,-1),(32,.9,1),(32,.9,-1),(40,1.,1)]


def basis(z,translations=False):
    a,b = z
    fields = (1j*np.stack((b,a)),np.stack((b,-a)),1j*np.stack((a,-b)))
    if translations:
        for axis in (1,2,3):
            def aligned(i):
                u = np.roll(z,i,axis)
                return u*np.exp(-1j*np.angle((z.conj()*u).sum(0)))
            fields += (aligned(-1)-aligned(1),)
    m = np.stack([(frame(z).conj()*v).sum(0).ravel().view(float) for v in fields])
    q,r = np.linalg.qr(m.T)
    if np.min(abs(r.diagonal()))<1e-8:
        raise ValueError('dependent rotation generators')
    return q


def projected(z,p,h,translations=False):
    H = hessian(z,p,h)
    q = basis(z,translations)
    def apply(x):
        r = q@(q.T@x)
        y = H@(x-r)
        return y-q@(q.T@y)+r
    return LinearOperator(H.shape,matvec=apply,dtype=float),q,H


def mode(z,p,h,translations=False):
    op,q,H = projected(z,p,h,translations)
    x = np.random.default_rng(920).normal(size=op.shape[0])
    vals,vecs = eigsh(op,k=1,which='SA',v0=x,ncv=38,tol=1e-5,maxiter=500)
    v = vecs[:,0]
    if v[np.argmax(abs(v))]<0:
        v = -v
    value = vals[0]
    return (v.view(complex).reshape(z.shape[1:]),value,np.linalg.norm(op@v-value*v),
            np.linalg.norm(H@v-value*v),np.linalg.norm(q.T@v))


HEADER = ('n p sign energy radius q gradient eigenvalue scaled residual full_residual '
          'rotation translation angle curvature delta_minus delta_plus q_minus q_plus').split()


def probe(case,z,t,value,res,full,rot):
    from shape_modes import overlaps
    n,p,sign = case
    h = 16/n
    (a,b,_,_),g = functional(z,p,h)
    trans = overlaps(z,t)[1]
    q = charge(z)[0]
    for angle in (.0005,.001,.005,.02):
        s = angle/abs(t).max()
        results = []
        for v in (-s,s):
            u = deform(z,t,v)
            (e,f,_,_),_ = functional(u,p,h)
            results.append((e+f-(a+b),charge(u)[0]))
        (dm,qm),(dp,qp) = results
        yield (*case,a+b,radius(z,h),q,abs(g).max(),value,value/h**3,res,full,rot,
               trans,angle,(dm+dp)/s**2,dm,dp,qm,qp)


def run(case):
    n,p,sign = case
    z = prepare(*case)
    return [list(probe(case,z,*mode(z,p,16/n,flag))) for flag in (False,True)]


if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as pool,open('docs/branch_stability.csv','w') as f,open('docs/branch_internal.csv','w') as g:
        a,b = (csv.writer(stream,lineterminator='\n') for stream in (f,g))
        for out in (a,b):
            out.writerow(HEADER)
        for rows,internal in pool.imap(run,CASES):
            a.writerows(rows)
            b.writerows(internal)
