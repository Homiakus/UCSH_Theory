"""Velocity projection and independent projector stencils for the native branch."""
import csv
from multiprocessing import Pool
import numpy as np
from branch_transport import H, translation, density, motion, prepare, project, NATIVE

HEADER = 's dt t dx pstart p2 p4 p6 vx kinetic transfer residual outside potential'
JOBS = [j[2:] for j in NATIVE] + [(s,.03125) for s in (.2,-.2)]


def slopes(z):
    # Negative x derivative of zz*, acting on z, projected horizontally.
    def sample(k):
        u = np.roll(z,k,1)
        return u*(u.conj()*z).sum(0)
    a,b,c = [project(z,sample(k)-sample(-k)) for k in (1,2,3)]
    return a/(2*H),(8*a-b)/(12*H),(45*a-9*b+c)/(60*H)


def inner(a,b):
    return 4*H**3*np.vdot(a,b).real


def split(z,w):
    basis = np.stack([translation(z,i) for i in (1,2,3)])
    flat = basis.reshape(3,-1)
    mass = 4*H**3*(flat.conj()@flat.T).real
    p = np.array([inner(a,w) for a in basis])
    v = np.linalg.solve(mass,p)
    remainder = w-np.einsum('i,i...->...',v,basis)
    return p,v,p@v/2,2*H**3*(abs(remainder)**2).sum(0)


def run(job):
    z,s,dt = job
    n = z.shape[1]
    phase = np.exp(2j*np.pi*np.arange(n)/n)
    r = H*np.minimum(np.arange(n),n-np.arange(n))
    ball = sum(x*x for x in np.ix_(r,r,r))<=16
    kernel = np.fft.fftn(ball)
    rows = []
    for t,u,w,(e2,e4,_,_) in motion(z,s*translation(z),dt,24,H):
        if t%2:
            continue
        d = density(u,w,H)
        moment = phase@d.sum(axis=(1,2))
        if not t:
            origin = moment
        dx = np.angle(moment/origin)*n*H/(2*np.pi)
        core = np.fft.ifftn(kernel*np.fft.fftn(d)).real
        center = np.unravel_index(core.argmax(),core.shape)
        outside = ~np.roll(ball,center,(0,1,2))
        p,v,k,res = split(u,w)
        rows.append((s,dt,t,dx,p[0],*[inner(a,w) for a in slopes(u)],
                     v[0],inner(w,w)/2,k,res.sum(),res[outside].sum(),e2+e4))
    return rows


def save(z):
    with Pool(6) as pool,open('docs/momentum.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(HEADER.split())
        for rows in pool.imap(run,[(z,*j) for j in JOBS]):
            out.writerows(rows)
            f.flush()


if __name__=='__main__':
    save(prepare(32,1.,1))
