"""Constrained Newton search for pinned two-peak profiles."""
import csv
import sys
import numpy as np
from scipy.sparse.linalg import LinearOperator, minres
from pair_force import stationary, pair, kinetic, response, energy


def solve(u,r,phase):
    w = pair(u,r,phase).real
    n = u.size
    mu = (w*(kinetic(w)-response(w*w,30,100)*w)).sum()/2
    for _ in range(14):
        p = w*w
        diag = -response(p,30,100)-mu
        residual = np.r_[(kinetic(w)+diag*w).ravel(),1-p.sum()/2]
        err = np.linalg.norm(residual)
        if err<1e-10:
            break
        def jac(x):
            v = x[:-1].reshape(w.shape)
            h = kinetic(v)+(diag-60*p/(1+100*p)**2)*v-x[-1]*w
            return np.r_[h.ravel(),-(w*v).sum()]
        op = LinearOperator((n+1,n+1),matvec=jac,dtype=float)
        step,info = minres(op,-residual,rtol=1e-12,maxiter=600)
        if info:
            break
        w += step[:-1].reshape(w.shape)
        mu += step[-1]
    h = kinetic(w)-(response(w*w,30,100)+mu)*w
    return w,mu,np.hypot(np.linalg.norm(h),1-(w*w).sum()/2)


def diagnose(u,r,phase):
    w,mu,err = solve(u,r,phase)
    if err >= 1e-9:
        return (r,phase,err,'failed',*(['']*6))
    line = (w*w).sum(axis=(1,2))
    peaks = np.flatnonzero((line>np.roll(line,1))&(line>np.roll(line,-1))&
                           (line>.2*line.max()))
    # Opposite amplitude changes in the two lobes, projected off w.
    v = np.sign(np.arange(len(u))-len(u)//2)[:,None,None]*w
    v -= w*(v*w).sum()/(w*w).sum()
    v /= np.linalg.norm(v)
    p = w*w
    curvature = (v*(kinetic(v)-(response(p,30,100)+mu+60*p/(1+100*p)**2)*v)).sum()
    return (r,phase,err,"converged",w.min(),mu,len(peaks),np.ptp(peaks) if len(peaks) else 0,
            energy(w,30,100)-2*energy(u,30,100),curvature)


if __name__ == '__main__':
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('start phase residual status minimum mu peaks separation excess tangent'.split())
    u,_,_ = stationary((64,16,16),30,100)
    for r in (20,18,16,14,12):
        for phi in (0,np.pi):
            out.writerow(diagnose(u,r,phi))
