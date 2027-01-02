"""Continuum fixed-shape experiment, independent of the lattice minimizer."""
import csv
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar


def response(x,p):
    if p == 0:
        return np.log1p(x)
    return np.expm1(p*np.log1p(x))/p


def profile(order=64):
    # Unit support, u = cos(theta) with polar axis x. Map as in hopf.texture.
    nodes,w = leggauss(order)
    r,u = (1+nodes[:,None])/2,nodes[None,:]
    f = -np.pi*(1-np.sin(np.pi*r/2))
    a = (np.pi**2/2*np.cos(np.pi*r/2))**2
    b = (np.sin(f)/r)**2
    trace = 4*(a*(1-u**2)+b*(1+u**2))
    area = 16*b*(a*(1-u**2)+b*u**2)
    weight = np.pi*w[:,None]*w[None,:]*r*r
    return trace,area,weight


def cost(data,radius,p,kappa=4.):
    trace,area,weight = data
    if radius<=0 or kappa<=0 or not 0<=p<=1:
        raise ValueError('positive radius and kappa, 0 <= p <= 1 required')
    x = kappa**2*area/radius**4
    return .5*np.sum(weight*(radius*trace+radius**3*response(x,p)/kappa))


def optimum(data,p,kappa=4.):
    if p<=.75:
        return None
    res = minimize_scalar(lambda s:cost(data,np.exp(s),p,kappa),
                          bounds=(-12,8),method='bounded',options={'xatol':1e-11})
    if not res.success or not -11.99<res.x<7.99:
        raise RuntimeError('minimum outside scan')
    return np.exp(res.x)


def scan():
    data = profile()
    for p in (0.,.5,.75,.8,.9,1.):
        target = optimum(data,p)
        for radius in np.geomspace(.01,40,81):
            yield p,radius,cost(data,radius,p),target


if __name__ == '__main__':
    with open('docs/energy_law.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['p','radius','energy','minimum_radius'])
        out.writerows(scan())
