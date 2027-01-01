"""Periodic core clusters and a sufficient south-pole exclusion test."""
from itertools import combinations
import numpy as np
from scipy.ndimage import maximum_filter, label
from hopf_pair import charge


def misses_south(u):
    # First try a meridian for each cube touching the southern hemisphere,
    # then search for a tilted separating plane.
    a,b = u
    high = abs(b)**2 >= .5-1e-12
    idx = np.argwhere(maximum_filter(high,2,mode='wrap',origin=-1))
    if not len(idx):
        return True
    corners = np.array(list(np.ndindex(2,2,2)))
    w = (a.conj()*b)[tuple(((idx[:,None,:]+corners)%len(a)).transpose(2,0,1))]
    theta = np.sort(np.angle(w),axis=1)
    gaps = np.diff(theta,axis=1,append=theta[:,:1]+2*np.pi)
    j = np.argmax(gaps,axis=1)
    i = np.arange(len(j))
    mid = theta[i,j]+gaps[i,j]/2+np.pi
    failed = np.any((w*np.exp(-1j*mid[:,None])).real<=1e-12,axis=1)
    if not failed.any():
        return True
    # A tilted open hemisphere containing the corners and the north pole
    # excludes the south pole for every normalized convex interpolation.
    p = abs(b)**2
    h = p[tuple(((idx[failed,None,:]+corners)%len(a)).transpose(2,0,1))]
    d = w[failed]
    spins = np.stack((2*d.real,2*d.imag,1-2*h),axis=-1)
    north = np.broadcast_to([0.,0.,1.],(len(spins),1,3))
    return separated(np.concatenate((spins,north),axis=1))


def separated(points):
    # Check candidate normals to triangular faces. Accept only with an
    # explicit strict margin at every vertex, including the north pole.
    triples = np.array(list(combinations(range(points.shape[1]),3)))
    for block in np.array_split(points,1+len(points)//128):
        a,b,c = (block[:,i] for i in triples.T)
        normals = np.cross(b-a,c-a)
        normals /= np.maximum(np.linalg.norm(normals,axis=-1,keepdims=True),1e-14)
        dots = normals@block.transpose(0,2,1)
        good = (dots.min(axis=2)>1e-10)|(dots.max(axis=2)<-1e-10)
        if not good.any(axis=1).all():
            return False
    return True


def expand(mask,r):
    return maximum_filter(mask,2*r+1,mode='wrap')


def clusters(core,collar=1):
    # Merge touching collars, including diagonal and periodic contacts.
    mask = expand(core,collar)
    tags,count = label(np.pad(mask,1,mode='wrap'),np.ones((3,3,3)))
    inner = tags[1:-1,1:-1,1:-1]
    parent = list(range(count+1))

    def root(i):
        while parent[i]!=i:
            i = parent[i]
        return i

    if count>1:
        wrapped = np.pad(inner,1,mode='wrap')
        for i,j in np.unique(np.stack((tags,wrapped),axis=-1)[tags!=wrapped],axis=0):
            parent[root(i)] = root(j)
    merged = np.array([root(i) for i in range(count+1)])[inner]
    return [core & (merged==i) for i in np.unique(merged[core])]


def capped(u,region):
    v = np.zeros_like(u)
    v[0] = 1
    v[:,region] = u[:,region]
    return charge(v)[0]


def detect(u,collar=1):
    core = abs(u[1])**2>=.5
    if not core.any():
        return 'N',0
    groups = clusters(core,collar)
    n = len(groups)
    if misses_south(u):
        return 'S',n
    if n==1:
        return 'B',n
    values = []
    for g in groups:
        q = [capped(u,expand(g,r)) for r in (collar,2*collar)]
        if q[0] is None or q[0]!=q[1]:
            return '?',n
        values.append(q[0])
    if charge(u)[0]!=sum(values):
        return '?',n
    nonzero = sorted(q for q in values if q)
    if not nonzero:
        return 'Z',n
    return ('P' if nonzero==[-1,1] else 'O'),n
