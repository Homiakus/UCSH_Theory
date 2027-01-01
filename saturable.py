"""Saturable DNLS on a periodic 3D grid, spacing one."""
import numpy as np


def kinetic(z):
    return z-sum(np.roll(z,s,a) for s in (-1,1) for a in range(3))/6


def response(p,g,s):
    return g*p/(1+s*p)


def energy(z,g,s):
    p = abs(z)**2
    potential = g*p*p/2 if s == 0 else g*(s*p-np.log1p(s*p))/s**2
    return (z.conj()*kinetic(z)).real.sum()-potential.sum()


def stationary(shape,g,s,steps=2500):
    r2 = sum((x-n//2)**2 for x,n in zip(np.ogrid[tuple(slice(n) for n in shape)],shape))
    u = np.exp(-r2/(2*2.4**2))
    u /= np.sqrt((u*u).sum())
    for i in range(steps+1):
        h = kinetic(u)-response(u*u,g,s)*u
        mu = (u*h).sum()
        residual = h-mu*u
        err = np.sqrt((residual**2).sum())
        if err < 1e-10 or i == steps:
            return u,mu,err
        u -= .6*residual
        u /= np.sqrt((u*u).sum())


def evolve(z,g,s,dt,duration):
    axes = np.meshgrid(*(2*np.pi*np.fft.fftfreq(n) for n in z.shape),
                       sparse=True,indexing='ij')
    phase = np.exp(-1j*dt*sum(1-np.cos(x) for x in axes)/3)
    steps = round(duration/dt)
    if not np.isclose(steps*dt,duration):
        raise ValueError('duration must be a multiple of dt')
    yield 0,z
    for i in range(1,steps+1):
        z = z*np.exp(.5j*dt*response(abs(z)**2,g,s))
        z = np.fft.ifftn(np.fft.fftn(z)*phase)
        z *= np.exp(.5j*dt*response(abs(z)**2,g,s))
        yield i*dt,z


def shift_fit(a,b):
    # density overlap, all axial translations
    c = np.fft.ifft((np.fft.fft(abs(a),axis=0).conj()*
                     np.fft.fft(abs(b),axis=0)).sum(axis=(1,2))).real
    n = len(a)
    return (c.argmax()+n//2)%n-n//2,c.max()**2/((abs(a)**2).sum()*(abs(b)**2).sum())


def prepare(u,j,angle=None):
    x = (np.arange(len(u))-len(u)//2)[:,None,None]
    q = 2*np.pi*j/len(u)
    z = u*np.exp(1j*q*x)
    if angle is not None:
        z = np.roll(z,-10,0)+np.exp(1j*angle)*np.roll(z.conj(),10,0)
        z *= np.sqrt(2/(abs(z)**2).sum())
    return z


def experiment(shape,dt,j,angle=None,g=30,s=100):
    u,mu,err = stationary(shape,g,s)
    z = prepare(u,j,angle)
    ref = u if angle is None else abs(z)
    x = (np.arange(len(u))-len(u)//2)[:,None,None]
    p0 = abs(z)**2
    e0 = energy(z,g,s)
    for t,v in evolve(z,g,s,dt,144):
        if not np.isclose(t%12,0):
            continue
        p = abs(v)**2
        shift,fit = shift_fit(ref,v)
        center = np.angle((p*np.exp(2j*np.pi*x/len(u))).sum())*len(u)/(2*np.pi)
        yield (len(u),shape[1],dt,j,angle,t,mu,err,e0,energy(v,g,s)-e0,
               p.sum()-p0.sum(),center,shift,fit,p.max()/p0.max(),
               p[abs(x[:,0,0])<=4].sum()/p.sum(),p[len(u)//2:].sum()/p.sum(),
               p.sum(axis=(1,2)).argmax()-len(u)//2)


if __name__ == '__main__':
    import csv
    import sys
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('nx ny dt j angle t mu residual energy drift norm_error center shift fit peak_ratio middle right max_x'.split())
    for shape in [(48,16,16),(48,24,24)]:
        for dt in (.4,.2):
            for j in (0,2,4,6):
                out.writerows(experiment(shape,dt,j))
            for angle in (0,np.pi/2,np.pi):
                out.writerows(experiment(shape,dt,4,angle))
