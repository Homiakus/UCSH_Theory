"""Finite-volume tests of response, stability and formation."""
import csv
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from saturable import stationary, kinetic, energy, response, evolve


def spectrum(u,mu,g,s,plus):
    # Restrict to u-perp and give the omitted direction eigenvalue 4.
    p = u*u
    diagonal = -mu-response(p,g,s)-int(plus)*2*g*p/(1+s*p)**2
    def apply(v):
        a = (v*u).sum()
        return v-a*u
    def action(x):
        v = x.reshape(u.shape)
        w = apply(v)
        return (apply(kinetic(w)+diagonal*w)+4*(v*u).sum()*u).ravel()
    op = LinearOperator((u.size,u.size),matvec=action,dtype=float)
    vals,vecs = eigsh(op,k=4,which='SA',tol=1e-10,
                      v0=np.random.default_rng(42).normal(size=u.size))
    err = max(np.linalg.norm(action(v)-a*v) for a,v in zip(vals,vecs.T))
    return (*vals,err)


def forced(u,f,dt,duration):
    x = (np.arange(len(u))-len(u)//2)[:,None,None]
    z = u.copy()
    phase = np.exp(.5j*dt*f*x)
    axes = np.meshgrid(*(2*np.pi*np.fft.fftfreq(n) for n in z.shape),
                       sparse=True,indexing='ij')
    free = np.exp(-1j*dt*sum(1-np.cos(a) for a in axes)/3)
    e0 = energy(u,30,100)-f*(x*u*u).sum()
    for i in range(1,round(duration/dt)+1):
        z = z*phase*np.exp(.5j*dt*response(abs(z)**2,30,100))
        z = np.fft.ifftn(np.fft.fftn(z)*free)
        z *= phase*np.exp(.5j*dt*response(abs(z)**2,30,100))
        if i*dt in (1,4,12,24,48,72):
            p = abs(z)**2
            center = (x*(p-u*u)).sum()
            drift = energy(z,30,100)-f*(x*p).sum()-e0
            yield i*dt,center,drift,p.sum()-1,p[[0,-1]].sum()


def local_match(v,u):
    # Compare complex amplitudes around the brightest site with the stationary core.
    center = np.unravel_index(abs(v).argmax(),v.shape)
    aligned = np.roll(v,np.array(v.shape)//2-center,axis=(0,1,2))
    mask = ((np.indices(v.shape)-len(v)//2)**2).sum(axis=0)<=9
    a,b = aligned[mask],u[mask]
    mass = (abs(a)**2).sum()
    ref = (b*b).sum()
    return mass,ref,abs(np.vdot(a,b))**2/(mass*ref),((abs(a)*b).sum())**2/(mass*ref)


def noise(n,seed,dt,density):
    z = 1+.001*np.random.default_rng(seed).standard_normal((n,)*3)
    z *= np.sqrt(z.size*density/(z*z).sum())
    e0 = energy(z,30,100)
    eps = (1-np.cos(2*np.pi/n))/3
    growth = np.sqrt(max(0,eps*(60*density/(1+100*density)**2-eps)))
    streak = np.zeros_like(z,dtype=int)
    longest = 0
    peak = 0
    for t,v in evolve(z,30,100,dt,600):
        p = abs(v)**2
        peak = max(peak,p.max()/density)
        streak = (streak+1)*(p>=8*density)
        longest = max(longest,streak.max())
    match = local_match(v,stationary(z.shape,30,100)[0]) if n==16 else ('',)*4
    return (n,seed,dt,density,growth,peak,p.max()/density,
            max(0,longest-1)*dt,energy(v,30,100)-e0,p.sum()-z.size*density,*match)


def run():
    with open('docs/stability.csv','w') as a, open('docs/inertia.csv','w') as b:
        spec,force = [csv.writer(f,lineterminator='\n') for f in (a,b)]
        spec.writerow('width mu stationary_error plus eig1 eig2 eig3 eig4 residual'.split())
        force.writerow('width F dt T curvature initial_inverse_mass dx acceleration mass energy_error norm_error edge'.split())
        for width in (16,24):
            u,mu,r = stationary((48,width,width),30,100)
            for plus in (False,True):
                spec.writerow((width,mu,r,plus,*spectrum(u,mu,30,100,plus)))
                a.flush()
            c = (u*np.roll(u,1,0)).sum()/3
            initial = c+((len(u)-1)**2-1)*(u[0]*u[-1]).sum()/3
            for f in (.0005,.002,.005):
                for dt in (.25,.125):
                    for left,right in zip(forced(u,-f,dt,72),forced(u,f,dt,72)):
                        t = left[0]
                        dx = (right[1]-left[1])/2
                        acc = 2*dx/t**2
                        force.writerow((width,f,dt,t,c,initial,dx,acc,f/acc,
                                        *np.maximum(np.abs(left[2:]),np.abs(right[2:]))))
                    b.flush()
    with open('docs/saturation_noise.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('side seed dt density rate peak final_peak longest drift norm_error local_mass reference_mass coherent density_fit'.split())
        for n,rho in [(8,1/512),(16,1/4096),(16,1/512)]:
            for seed in range(3):
                for dt in (.5,.25):
                    out.writerow(noise(n,seed,dt,rho))
                    f.flush()


if __name__ == '__main__':
    run()
