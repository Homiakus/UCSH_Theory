"""Locate affine zeros inside spacetime simplices, not necessarily at lattice nodes."""
from itertools import permutations
import numpy as np
from acoustic import save
from hopf import unit,texture,evolve_pair


def event(a,b):
    v = np.stack([unit(a),unit(b)],axis=-1)
    v = np.stack((v[0].real,v[0].imag,v[1].real,v[1].imag),axis=-1)
    n = len(v)
    lower,upper = v.min(axis=3),v.max(axis=3)
    for i in range(3):
        lower = np.minimum(lower,np.roll(lower,-1,i))
        upper = np.maximum(upper,np.roll(upper,-1,i))
    boxes = np.argwhere(((lower<=0)&(upper>=0)).all(axis=-1))
    for base in boxes:
        for order in permutations(range(4)):
            steps = np.vstack([np.zeros(4,dtype=int),np.eye(4,dtype=int)[list(order)].cumsum(0)])
            corners = steps+np.r_[base,0]
            values = v[tuple((corners%n).T)]
            mat = np.vstack((values.T,np.ones(5)))
            if abs(np.linalg.det(mat))<1e-12:
                continue
            weights = np.linalg.solve(mat,[0,0,0,0,1])
            if weights.min()>0:
                yield (*((weights@corners)[:3]-n/2+.5),weights@steps[:,3],
                       weights.min(),np.linalg.norm(weights@values))


def scan(dt):
    for t,u in evolve_pair(texture(32,15,1),dt,66):
        if t>65:
            for x,y,z,f,w,res in event(last,u):
                yield dt,t-dt+dt*f,x,y,z,w,res
        last = u


if __name__ == '__main__':
    save('hopf_event','dt t x y z min_weight residual',
         (row for dt in (.5,.25,.125) for row in scan(dt)))
