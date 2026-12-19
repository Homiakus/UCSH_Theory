"""Numerical cross-checks for sections 7-8. Requires NumPy."""
import unittest
from math import pi, exp, fsum
import numpy as np


def warped(eps, modes, levels, times):
    """Galerkin projection in periodic time, not a periodic finite-difference grid."""
    n = np.arange(-modes, modes+1)
    diff = n[:, None]-n[None, :]
    # w=1/a=1+eps*cos(t). Project w^2 directly to avoid edge errors.
    w2 = ((1+eps**2/2)*(diff == 0) + eps*(abs(diff) == 1)
          + eps**2/4*(abs(diff) == 2))
    dw = 1j*diff*eps/2*(abs(diff) == 1)
    totals = np.zeros((2,len(times)))
    for k in range(levels):
        lam = k+1.5
        base = np.diag(n*n)+lam**2*w2
        # The other partner is the complex conjugate, hence isospectral.
        for i,op in enumerate((base,base+lam*dw)):
            z = np.outer(times,np.linalg.eigvalsh(op))
            totals[i] += 4*(k+1)*(k+2)*np.sum((1-z/2)*np.exp(-z),axis=1)
    return totals*np.array(times)


def limits(eps):
    x = np.arange(4096)*(2*pi/4096)
    a = 1/(1+eps*np.cos(x))
    adot = eps*np.sin(x)*a**2
    static = -pi*np.mean(a)/4
    motion = pi*np.mean(a*adot**2)
    return np.array([static-5*motion/8,static-motion/4])


class Dynamics(unittest.TestCase):
    def test_moving_product(self):
        ts = [.08,.04,.02,.01]
        for eps in (0.,.35):
            target = limits(eps)
            values = warped(eps,72,100,ts)
            refined = warped(eps,84,116,ts)
            print('epsilon',eps,'split, geometric, limits',values[:,-1],target)
            np.testing.assert_allclose(values,refined,atol=1e-8,rtol=0)
            np.testing.assert_allclose(values[:,-1],target,atol=.001,rtol=0)
            if eps:
                self.assertGreater(values[1,-1]-values[0,-1],.05)
                self.assertLess(abs(values[0,-1]-target[0]),abs(values[0,0]-target[0])/3)

    def test_four_sphere(self):
        # Unit S4, |D|=n, both signs. A0=2/3, A2=-2/3.
        for s in (.01,.005,.002):
            total = fsum(4*(n**3-n)/3*(1-s*n*n/2)*exp(-s*n*n)
                         for n in range(2,300))
            self.assertAlmostEqual(total+1/(3*s),11/90,delta=.0005)

    def test_internal_matrix(self):
        m = np.array([[1.,1j],[-1j,2.]])
        mu, vectors = np.linalg.eigh(m)
        # Independent sum on a flat 4-torus via factorized lattice moments.
        for s in (.1,.05,.025):
            p = np.arange(-60,61)
            z = np.exp(-s*p*p)
            a,b = z.sum(),(p*p*z).sum()
            raw = 4*sum(exp(-s*x*x)*((1-s*x*x/2)*a**4-2*s*b*a**3) for x in mu)
            counter = 2*pi**2/s*np.trace(m@m
                                          @ vectors @ np.diag(np.exp(-s*mu**2))
                                          @ vectors.conj().T).real
            self.assertGreater(abs(raw),100)
            self.assertAlmostEqual(raw+counter,0,places=8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
