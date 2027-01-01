"""Frozen-profile phase response and finite-time 3D transport in DNLS."""
import csv
import sys
import numpy as np
from self_trapping import frames


def link(z):
    return np.sum(z.conj()*np.roll(z,-1,axis=0))/3


def energy(z,g):
    kinetic = sum(np.sum(abs(z-np.roll(z,1,axis=a))**2) for a in range(3))/6
    return kinetic-g*np.sum(abs(z)**4)/2


def boost(z,j):
    n = len(z)
    return z*np.exp(2j*np.pi*j*np.arange(n)[:,None,None]/n)


def background(seed):
    z = 1+.001*np.random.default_rng(seed).standard_normal((8,)*3)
    z /= np.linalg.norm(z)
    for _, u, _, _ in frames(z,128,.02,120):
        pass
    return u


def gaussian(n=24):
    r2 = ((np.indices((n,)*3)-n//2)**2).sum(axis=0)
    z = np.exp(-r2/(2*2.4**2))
    return z/np.linalg.norm(z)


def trial(z,g,j,dt,duration=24):
    n = len(z)
    start = abs(z)**2
    site = start.argmax()
    v = boost(z,j)
    e0 = energy(v,g)
    ring = np.exp(2j*np.pi*np.arange(n)/n)
    angles = []
    error = 0
    for t,u,p,_ in frames(v,g,dt,duration):
        angles.append(np.angle(ring @ p.sum(axis=(1,2))))
        if round(t/dt)%20 == 0 or t == duration:
            error = max(error,abs(energy(u,g)-e0))
    dx = (np.unwrap(angles)[-1]-angles[0])*n/(2*np.pi)
    shifts = np.arange(-n//2,n//2)
    fits = [np.sum(np.sqrt(p*np.roll(start,s,axis=0)))**2 for s in shifts]
    return (n,g,j,dt,link(z).real,link(z).imag,e0-energy(z,g),link(v).imag,
            dx,shifts[np.argmax(fits)],max(fits),p.max()/start.max(),
            p.flat[site]/start.max(),error,abs(p.sum()-1))


if __name__ == '__main__':
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('seed n g j dt A B delta_E current dx shift overlap peak_ratio site_ratio energy_error norm_error'.split())
    for seed in range(3):
        z = background(seed)
        for j in (0,-1,1,-2,2):
            for dt in (.02,.01):
                out.writerow((seed,*trial(z,128,j,dt)))
    for g in (0,6,7,8,10,12,14,16,20,40):
        for j in (0,1,2,3,4):
            for dt in (.2,.1):
                out.writerow((-1,*trial(gaussian(),g,j,dt)))
