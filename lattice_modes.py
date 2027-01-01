"""Infinite hypercubic lattice, lattice spacing and hbar equal to one."""
import csv
import math
import sys
from functools import lru_cache
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ive, j0
from scipy.linalg import toeplitz


@lru_cache(maxsize=8192)
def green(d, gap, r=0, moment=0):
    """Resolvent kernel at axial separation r for L=I-A/(2d), or -G'."""
    if d < 1 or gap < 0 or r < 0 or moment not in (0, 1):
        raise ValueError("invalid dimension, separation, gap or moment")
    if gap == 0 and d <= 2*(moment+1):
        return math.inf
    def integrand(t):
        return (math.exp(-gap*t)*t**moment*ive(r,t/d)*ive(0,t/d)**(d-1))
    value, error = quad(integrand, 0, np.inf, epsabs=1e-13, epsrel=1e-11, limit=300)
    if not np.isfinite(value) or error > 1e-9*max(value,1e-3):
        raise ArithmeticError("unresolved Green integral")
    return value


def critical(d):
    return 1/green(d,0.)


def depth(d, gap, scale=1.):
    """Depth for a prescribed binding energy under scale*L."""
    if scale <= 0 or gap <= 0:
        raise ValueError("positive gap and scale required")
    return scale/green(d,gap/scale)


def bound_mass(d, gap):
    """Probability at the attractive site in the normalized eigenvector."""
    return green(d,gap)**2/green(d,gap,0,1)


def modes(d, sites, spacing, g=1.5):
    """All positive binding energies in the guaranteed isolated regime."""
    if g <= 1 or sites < 1 or spacing < 2:
        raise ValueError("require nonadjacent wells and depth above one")
    def eigenvalues(x):
        return np.linalg.eigvalsh(toeplitz([green(d,x,k*spacing) for k in range(sites)]))
    return np.array([brentq(lambda x: eigenvalues(x)[k]-1/g,
                            (g-1)/2,g+1e-6,xtol=1e-14)
                     for k in range(sites)])


def experiment(out, memory):
    w = csv.writer(out,lineterminator="\n")
    w.writerow("d scale critical_depth gap required_depth center_probability rms_speed return_t1".split())
    v = csv.writer(memory,lineterminator="\n")
    v.writerow("d sites spacing depth min_gap max_gap width time_99".split())
    for d in range(1,7):
        for scale in sorted({1,d}):
            for gap in (.01,.1,.5):
                w.writerow([d,scale,scale*critical(d),gap,depth(d,gap,scale),
                            bound_mass(d,gap/scale),scale/math.sqrt(2*d),j0(scale/d)**(2*d)])
        for sites in (2,4):
            for spacing in (2,4,6):
                energies = modes(d,sites,spacing)
                width = energies[-1]-energies[0]
                v.writerow([d,sites,spacing,1.5,energies[0],energies[-1],width,
                            2*math.acos(math.sqrt(.99))/width])


if __name__ == '__main__':
    with open(sys.argv[1], 'w', newline='') as memory:
        experiment(sys.stdout, memory)
