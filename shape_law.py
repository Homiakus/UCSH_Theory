"""Free lattice relaxation of the continuum area response on periodic CP1."""
import csv
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize
from energy_law import response
from skyrme import initial,project,unit
from skyrme_static import radius
from hopf_pair import charge

PLANES = ((0,1),(1,2),(2,0))


def average(f,i,j,back=False):
    step = -1 if back else 1
    a = f+np.roll(f,step,i)
    return (a+np.roll(a,step,j))/4


def functional(z,p,h,k=4.):
    adj = [np.roll(z,-1,i+1) for i in range(3)]
    links = [(z.conj()*v).sum(0) for v in adj]
    sq = [abs(l)**2 for l in links]
    low = min(a.min() for a in sq)
    if low<1e-14:
        raise ValueError('antipodal spins on a bond')
    e2 = -2*h*sum(np.log(a).sum() for a in sq)
    flux = []
    for i,j in PLANES:
        a,b = links[i],links[j]
        flux.append(np.angle(a*np.roll(b,-1,i)*(b*np.roll(a,-1,j)).conj()))
    x = 4*k*k/h**4*sum(average(f*f,i,j) for (i,j),f in zip(PLANES,flux))
    ep = h**3/(2*k)*response(x,p).sum()
    weight = (1+x)**(p-1)
    curls = [np.zeros_like(sq[0]) for _ in range(3)]
    for (i,j),f in zip(PLANES,flux):
        w = f*average(weight,i,j,True)
        curls[i] += w-np.roll(w,1,j)
        curls[j] += np.roll(w,1,i)-w
    g = np.zeros_like(z)
    for i,l in enumerate(links):
        w = (-4*h-4j*k/h*curls[i])*l.conj()/sq[i]
        g += adj[i]*w+np.roll(z*w.conj(),1,i+1)
    return (e2,ep,low,max(abs(f).max() for f in flux)),project(z,g)


def solve(args,return_field=False,start=None):
    n,length,p,noise = args
    h = length/n
    z = initial(n,.42*n,1) if start is None else start
    if noise:
        rng = np.random.default_rng(42)
        z = unit(z+noise*(rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)))
    q0 = charge(z)[0]

    def objective(x):
        v = x.view(complex).reshape(z.shape)
        (a,b,_,_),g = functional(unit(v),p,h)
        g /= np.linalg.norm(v,axis=0)
        return a+b,g.ravel().view(float)

    steps = 0
    for _ in range(3):
        res = minimize(objective,np.ascontiguousarray(z).ravel().view(float),
                       jac=True,method='L-BFGS-B',
                       options=dict(maxiter=250,ftol=1e-13,gtol=1e-7,maxcor=5))
        steps += res.nit
        z = unit(res.x.view(complex).reshape(z.shape))
        (a,b,low,flux),g = functional(z,p,h)
        grad = abs(g).max()
        if grad<1e-4:
            break
    if return_field:
        return z
    q,err = charge(z)
    return (*args,h,q0,q,err,steps,grad,a,b,a+b,radius(z,h),low,flux)


HEADER = 'n length p noise h initial_q q gauge_error steps gradient E2 Ep energy radius min_overlap max_flux'


def save(path,jobs):
    with Pool(6) as pool,open(path,'w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(HEADER.split())
        for row in pool.imap(solve,jobs,1):
            out.writerow(row)
            f.flush()


if __name__=='__main__':
    save('docs/shape_law.csv',[(n,16,p,0.) for n in (24,32,40)
                               for p in (.7,.75,.8,.85,.9,1.)])
