"""UCSH 4.8. SU(2) tree kernel; all momenta incoming, g=1.
Complex Euclidean vectors use bilinear contractions. Continue energy with
p[0]=i E. s is the spectral scale, not a Mandelstam variable.
"""
from itertools import permutations
import numpy as np
from verify_extension import dot2, vertex

CHANNELS = ((0,1,2,3),(0,2,1,3),(0,3,1,2))


def roots(z,b):
    return np.sqrt(1+np.asarray(z,dtype=complex)/b)


def dd1(x,y,b):
    a,d = roots([x,y],b)
    return -1/(b*a*d*(a+d))


def dd2(x,y,z,b):
    a,d,e = roots([x,y,z],b)
    return (a+d+e)/(b*b*a*d*e*(a+d)*(d+e)*(a+e))


def contact(p,a,c,s=.6,b=5/3):
    """Four multilinear terms: F2F2, F2Q1F1, L2 insertion, L1 L1 insertion."""
    out = np.zeros(4,complex)
    x = s*np.sum(p*p,axis=1)
    for i,j,k,l in permutations(range(4)):
        v = p[k]+p[l]
        mid = s*(v@v)
        col = np.cross(c[i],c[j])@np.cross(c[k],c[l])
        out[0] += col*dot2(a[i],a[j],a[k],a[l])/(8*roots(mid,b))
        right = (v+p[l])@a[k]
        out[1] += col*s*dd1(mid,x[l],b)*right*dot2(a[i],a[j],p[l],a[l])/2
        nested = c[i]@np.cross(c[j],np.cross(c[k],c[l]))
        pair = nested*dot2(p[i],a[i],p[l],a[l])/2
        out[2] += pair*s*dd1(x[i],x[l],b)*(a[j]@a[k])
        out[3] += pair*s*s*dd2(x[i],mid,x[l],b)*((v-p[i])@a[j])*right
    return out


def current(p,a,i,j,s,b):
    """Contraction of the color-stripped cubic kernel with two external legs."""
    momenta = np.array([p[i],p[j],-p[i]-p[j]],complex)
    return np.array([vertex(momenta,np.array([a[i],a[j],e]),s,b)
                     for e in np.eye(4)])


def exchange(p,a,c,s=.6,b=5/3,xi=1):
    out = np.zeros(3,complex)
    for n,(i,j,k,l) in enumerate(CHANNELS):
        color = np.cross(c[i],c[j])@np.cross(c[k],c[l])
        if color == 0:
            continue
        q = p[i]+p[j]
        z = q@q
        if abs(z)<1e-13:
            raise ValueError("singular exchange channel")
        u,v = current(p,a,i,j,s,b),current(p,a,k,l,s,b)
        out[n] = color*(u@v+(xi-1)*(u@q)*(v@q)/z)*roots(s*z,b)/z
    return out


def amplitude(p,a,c,s=.6,b=5/3,xi=1):
    """Reduced tree coefficient, suppressing coupling and common phase."""
    return contact(p,a,c,s,b).sum()+exchange(p,a,c,s,b,xi).sum()


def event(energy,theta):
    u,v = np.sin(theta),np.cos(theta)
    p = energy*np.array([[1j,0,0,1],[1j,0,0,-1],[-1j,-u,0,-v],[-1j,u,0,v]])
    a = np.array([[0,1,0,0],[0,1,0,0],[0,v,0,-u],[0,v,0,-u]],complex)
    c = np.eye(3)[[0,1,0,1]]
    return p,a,c
