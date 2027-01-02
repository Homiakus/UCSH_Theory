"""Lowest Ritz direction and independent signed energy probes."""
import csv
from multiprocessing import Pool
import numpy as np
from scipy.sparse.linalg import eigsh
from shape_law import functional,solve,charge
from shape_hessian import hessian,deform


def lowest(z,p,h):
    op = hessian(z,p,h)
    x = np.random.default_rng(714).normal(size=op.shape[0])
    vals,vecs = eigsh(op,k=1,which='SA',v0=x,ncv=32,tol=1e-6,maxiter=500)
    v = vecs[:,0]
    if v[np.argmax(abs(v))]<0:
        v = -v
    return v.view(complex).reshape(z.shape[1:]),vals[0],np.linalg.norm(op@v-vals[0]*v)


def branch(z,t,p,sign):
    n = z.shape[1]
    start = deform(z,t,.05*sign/abs(t).max())
    return (sign,*solve((n,16,p,0.),start=start))


def overlaps(z,t):
    """Fractions of squared norm explained by rotations, then translations."""
    from shape_hessian import frame
    a,b = z
    vectors = [1j*np.stack((b,a)),np.stack((b,-a)),1j*np.stack((a,-b))]
    for i in (1,2,3):
        def aligned(step):
            u = np.roll(z,step,i)
            return u*np.exp(-1j*np.angle((z.conj()*u).sum(0)))
        vectors.append(aligned(-1)-aligned(1))
    m = np.stack([(frame(z).conj()*v).sum(0).ravel().view(float) for v in vectors])
    q,_ = np.linalg.qr(m.T)
    parts = (q.T@t.ravel().view(float))**2
    return parts[:3].sum(),parts[3:].sum()


def probe(z,p,length,t,val,err):
    from shape_hessian import frame
    n = z.shape[1]
    h = length/n
    (a,b,low,flux),g = functional(z,p,h)
    slope = np.vdot(frame(z)*t,g).real
    e = a+b
    rot,trans = overlaps(z,t)
    for angle in (.001,.01,.05):
        s = angle/abs(t).max()
        results = []
        for sign in (-1,1):
            v = deform(z,t,sign*s)
            (c,d,l,f),_ = functional(v,p,h)
            q,_ = charge(v)
            results.append((c+d-e,q,l,f))
        minus,plus = results
        yield (n,length,p,h,e,charge(z)[0],abs(g).max(),slope,val,val/h**3,err,rot,trans,
               angle,s,minus[0],plus[0],(minus[0]+plus[0])/s**2,minus[1],plus[1],
               min(low,minus[2],plus[2]),max(flux,minus[3],plus[3]))


HEADER = ('n length p h energy q gradient slope eigenvalue scaled residual rotation translation '
          'angle step delta_minus delta_plus curvature q_minus q_plus min_overlap max_flux').split()


def experiment(case):
    n,length,p = case
    z = solve((n,length,p,0.),True)
    t,val,err = lowest(z,p,length/n)
    branches = [branch(z,t,p,s) for s in (-1,1)] if length==16 else []
    return list(probe(z,p,length,t,val,err)),branches


def jobs():
    return [(n,L,p) for n,L in [(24,16),(32,16),(40,16),(24,12),(40,20)]
            for p in (.9,1.)]


def save(results):
    from shape_law import HEADER as fields
    with open('docs/shape_modes.csv','w') as f,open('docs/shape_branches.csv','w') as g:
        a,b = [csv.writer(stream,lineterminator='\n') for stream in (f,g)]
        a.writerow(HEADER)
        b.writerow(['sign',*fields.split()])
        for rows,branches in results:
            a.writerows(rows)
            b.writerows(branches)


if __name__=='__main__':
    with Pool(5) as pool:
        save(pool.imap(experiment,jobs()))
