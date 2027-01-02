"""Matrix-free second variation in the horizontal CP1 tangent frame."""
import numpy as np
from scipy.sparse.linalg import LinearOperator
from shape_law import PLANES,average


def frame(z):
    return np.stack((-z[1].conj(),z[0].conj()))


def shift(x,i):
    return np.roll(x,-1,i)


def curl(q):
    return [q[i]+shift(q[j],i)-shift(q[i],j)-q[j] for i,j in PLANES]


def adjoint(fs):
    out = [np.zeros_like(fs[0]) for _ in range(3)]
    for (i,j),f in zip(PLANES,fs):
        out[i] += f-np.roll(f,1,j)
        out[j] += np.roll(f,1,i)-f
    return out


def hessian(z,p,h,k=4.):
    e = frame(z)
    links = [(z.conj()*shift(z,i+1)).sum(0) for i in range(3)]
    if min(abs(l).min() for l in links)<1e-7:
        raise ValueError('singular link')
    f = [np.angle(links[i]*shift(links[j],i)*(links[j]*shift(links[i],j)).conj())
         for i,j in PLANES]
    if max(abs(a).max() for a in f)>=np.pi-1e-8:
        raise ValueError('flux on branch cut')
    scale = 4*k*k/h**4
    x = scale*sum(average(a*a,i,j) for a,(i,j) in zip(f,PLANES))
    weights = [average((1+x)**(p-1),i,j,True) for i,j in PLANES]
    coeff = 2*scale*(p-1)*(1+x)**(p-2)
    w = [-4*h-4j*k/h*c for c in adjoint([a*b for a,b in zip(f,weights)])]
    left = [(e.conj()*shift(z,i+1)).sum(0)/l for i,l in enumerate(links)]
    right = [(z.conj()*shift(e,i+1)).sum(0)/l for i,l in enumerate(links)]
    cross = [a*l.conj()/l for a,l in zip(w,links)]

    def apply(v):
        t = np.ascontiguousarray(v).view(complex).reshape(x.shape)
        near = [shift(t,i) for i in range(3)]
        r = [a*t.conj()+b*s for a,b,s in zip(left,right,near)]
        df = curl([a.imag for a in r])
        if p==1:
            dc = adjoint(df)
        else:
            dw = coeff*sum(average(a*b,i,j) for a,b,(i,j) in zip(f,df,PLANES))
            dc = adjoint([a*b+c*average(dw,i,j,True)
                          for a,b,c,(i,j) in zip(weights,df,f,PLANES)])
        result = 24*h*t
        for i in range(3):
            c = -4j*k/h*dc[i]-w[i]*r[i]
            result += left[i]*c+cross[i]*near[i]
            result += np.roll((right[i]*c).conj()+cross[i].conj()*t,1,i)
        return result.ravel().view(float)

    return LinearOperator((2*x.size,)*2,matvec=apply,dtype=float)


def deform(z,t,s):
    a = abs(t)*s
    return z*np.cos(a)+frame(z)*t*s*np.sinc(a/np.pi)
