"""Opposite-degree pairs and boundary-checked local diagnostics."""
import numpy as np
from hopf import degree
from skyrme import initial, functional, project
from skyrme_gauge import smooth
from skyrme_motion import motion


def pair(n=32,r=7,d=7,angle=0.):
    left = np.roll(initial(n,r,1),-d,axis=1)
    right = left[:,::-1].copy()
    right[1] *= np.exp(1j*angle)
    left[:,n//2:] = right[:,n//2:]
    return left


def approach(z,speed):
    grad = (np.roll(z,-1,1)-np.roll(z,1,1))/2
    return speed*np.sign(np.arange(z.shape[1])+.5-z.shape[1]/2)[:,None,None]*project(z,grad)


def charge(z):
    lift,err = smooth(z)
    if err>1e-8:
        return None,err
    a,b = degree(lift),degree(lift,1)
    return a if a==b else None,err


def local(z,offset=0):
    # Cap each half by the north pole. Check all retained boundary planes.
    n = z.shape[1]
    u = np.roll(z,-offset,axis=1)
    border = abs(u[1,[0,n//2-1,n//2,-1]])**2
    edge = border.max()
    if edge>=.5:
        return None,None,edge
    result = []
    for side in (slice(0,n//2),slice(n//2,None)):
        v = np.zeros_like(u)
        v[0] = 1
        v[:,side] = u[:,side]
        result.append(charge(v)[0])
    return *result,edge


def energy(z,v):
    return sum(functional(z,grad=False)[:2])+2*(abs(v)**2).sum()


def core(z):
    # Axial centroid of strongly reversed spin, on the left half.
    n = z.shape[1]
    w = np.maximum(abs(z[1,:n//2])**2-.5,0).sum(axis=(1,2))
    return (w@(n//2-.5-np.arange(n//2)))/w.sum() if w.sum()>0 else np.nan
