"""Fixed L=16. Compare vacuum waves and directed kicks without fitting c."""
import csv
from multiprocessing import Pool
import numpy as np
from branch_momentum import H, slopes, translation, motion, density, prepare
from branch_motion import charge
from skyrme import functional

SPEEDS = (.025,.2,.3)
HEADER = 'n s t dx p4 p6 kinetic potential q'


def wave(n,mode=1,eps=1e-5):
    # Rayleigh quotient of the linearized force at the vacuum.
    h = 16/n
    a = np.broadcast_to(eps*np.cos(2*np.pi*mode*np.arange(n)/n)[:,None,None],(n,4,4))
    z = np.stack([np.sqrt(1-a*a),a]).astype(complex)
    g = functional(z,h=h)[1][1]
    return np.sqrt(np.vdot(a,g).real/(4*h**3*np.vdot(a,a)))


def run(job):
    z,s = job
    n = z.shape[1]
    h = 16/n
    phase = np.exp(2j*np.pi*np.arange(n)/n)
    # Both imported differences include 1/H. Convert to 1/h.
    w0 = s*(H/h)*translation(z)
    rows = []
    for t,u,w,(a,b,_,_) in motion(z,w0,1/16 if n==24 else 1/32,24,h):
        if t%2:
            continue
        m = phase@density(u,w,h).sum(axis=(1,2))
        if not t:
            origin = m
        dx = np.angle(m/origin)*16/(2*np.pi)
        p = [4*h**3*(H/h)*np.vdot(d,w).real for d in slopes(u)[1:]]
        rows.append((n,s,t,dx,*p,2*h**3*np.vdot(w,w).real,a+b,charge(u)[0]))
    return rows


def save(z):
    with Pool(6) as pool,open(f'docs/dispersion{z.shape[1]}.csv','w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(HEADER.split())
        for rows in pool.imap(run,[(z,d*s) for s in SPEEDS for d in (1,-1)]):
            writer.writerows(rows)


def static_terms(z):
    """Axis-resolved static energies and a hypothetical temporal flux term."""
    h = 16/z.shape[1]
    links = [(z.conj()*np.roll(z,-1,i)).sum(0) for i in (1,2,3)]
    bonds = [-2*h*np.log(abs(l)**2).sum() for l in links]
    squares = []
    for i,j in ((0,1),(0,2),(1,2)):
        a,b = links[i],links[j]
        f = np.angle(a*np.roll(b,-1,i)*(b*np.roll(a,-1,j)).conj())
        squares.append(8/h*(f*f).sum())
    return (*bonds,*squares)


def snapshot(z):
    n = z.shape[1]
    with open(f'docs/static_terms{n}.csv','w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('n Ex Ey Ez Exy Exz Eyz'.split())
        writer.writerow((n,*static_terms(z)))


if __name__=='__main__':
    for n in (24,40):
        z = prepare(n,1.,1)
        snapshot(z)
        save(z)
