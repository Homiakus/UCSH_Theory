"""Periodic vortex loops on the staggered branch of saturable DNLS."""
import csv
import numpy as np
from acoustic import RHO
from saturable import evolve, kinetic, energy, response


def coordinates(n):
    return np.ogrid[tuple(slice(-n//2+.5,n//2+.5) for _ in range(3))]


def disk(n,r,x0,sign):
    x,y,z = coordinates(n)
    return sign*((x==x0-.5)&(y*y+z*z<r*r))


def phase(n,sheets):
    # Minimize the squared link differences after subtracting the branch sheet.
    k = 2-2*np.cos(2*np.pi*np.fft.fftfreq(n))
    d = k[:,None,None]+k[None,:,None]+k[None,None,:]
    d[0,0,0] = np.inf
    source = 2*np.pi*(np.roll(sheets,1,0)-sheets)
    return np.exp(1j*np.fft.ifftn(np.fft.fftn(source)/d).real)


def relax(unit,steps=80,floor=0):
    u = np.sqrt(RHO)*unit
    for _ in range(steps):
        h = kinetic(u)+(response(abs(u)**2,30,100)-response(RHO,30,100))*u
        u = unit*np.maximum(floor,abs(u)-.7*(unit.conj()*h).real)
    return u


def loops(u,graph=False):
    # Edge of dual lattice from voxel i-e_a to voxel i across face normal a.
    gradients = [np.angle(u.conj()*np.roll(u,-1,a)) for a in range(3)]
    adj = {}
    flux = []
    for a in range(3):
        b,c = (a+1)%3,(a+2)%3
        q = np.rint((gradients[b]+np.roll(gradients[c],-1,b)
                     -np.roll(gradients[b],-1,c)-gradients[c])/(2*np.pi)).astype(int)
        flux.append(q)
        for i in zip(*np.nonzero(q)):
            j = list(i)
            j[a] = (j[a]-1)%len(u)
            j = tuple(j)
            adj.setdefault(i,[]).append(j)
            adj.setdefault(j,[]).append(i)
    div = sum(np.roll(q,-1,a)-q for a,q in enumerate(flux))
    if div.any():
        raise ValueError('open vortex line')
    if graph:
        return adj
    components = []
    seen = set()
    for node in adj:
        if node in seen:
            continue
        todo = [node]
        points = []
        while todo:
            p = todo.pop()
            if p not in seen:
                points.append(p)
                seen.add(p)
                todo.extend(adj[p])
        coords = np.array(points)+1-len(u)//2
        components.append((len(points),coords[:,0].mean(),
                           np.hypot(coords[:,1],coords[:,2]).mean()))
    return sorted(components,reverse=True),sum(len(v)!=2 for v in adj.values())


def run(u,dt,duration,interval=12):
    carrier = (-1.)**np.indices(u.shape).sum(axis=0)
    z = u*carrier
    e0 = energy(z,30,100)
    mass = (abs(u)**2).sum()
    ref = np.full_like(u,np.sqrt(RHO))
    excess = 2*(u.conj()*kinetic(u)).real.sum()-energy(u,30,100)+energy(ref,30,100)
    excess -= response(RHO,30,100)*(mass-u.size*RHO)
    for t,v in evolve(z,30,100,dt,duration):
        if t%interval:
            continue
        w = v*carrier
        parts,bad = loops(w)
        p = (parts+[(0,'','')]*2)[:2]
        current = -(w.conj()*np.roll(w,-1,0)).imag.sum()/3
        yield (t,len(parts),bad,*p[0],*p[1],current,excess,energy(v,30,100)-e0,
               (abs(w)**2).sum()-mass,abs(w).min()**2/RHO)


if __name__ == '__main__':
    n = 40
    with open('docs/rings.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n r sign dt t count ambiguous nodes x radius nodes2 x2 radius2 current excess drift norm_error min_ratio'.split())
        for r,sign in [(6,1),(4,1),(8,1),(6,-1),(10,1)]:
            u = relax(phase(n,disk(n,r,0,sign)))
            for dt in (.5,.25):
                for row in run(u,dt,144):
                    out.writerow((n,r,sign,dt,*row))
                f.flush()
