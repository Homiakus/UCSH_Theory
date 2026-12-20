"""Section 17-18 tests. Run with OPENBLAS_NUM_THREADS=1."""
from itertools import combinations, permutations, product
import unittest
import numpy as np
from scattering import amplitude, contact, exchange, event, dd2, current


def projected_action(p,a,c):
    """Independent finite Fourier representation of the SU(2) action."""
    modes = sorted({tuple(sign*p[list(ix)].sum(axis=0))
                    for n in (1,2) for ix in combinations(range(4),n)
                    for sign in (-1,1)})
    ids = {m:i for i,m in enumerate(modes)}
    dim = 3*len(modes)
    partial = np.array([np.diag(1j*np.repeat(v,3)) for v in np.array(modes).T])
    fields = np.zeros((4,4,dim),complex)
    ad = np.zeros((4,4,dim,dim),complex)
    for l in range(4):
        for sign in (-1,1):
            q = sign*p[l]
            i = ids[tuple(q)]
            fields[l,:,3*i:3*i+3] = np.outer(a[l],c[l])
            for j,m in enumerate(modes):
                k = ids.get(tuple(m+q))
                if k is not None:
                    ad[l,:,3*k:3*k+3,3*j:3*j+3] = (
                        a[l,:,None,None]*np.cross(c[l],np.eye(3)).T)
    def evaluate(weights):
        field = np.einsum('i,ijk->jk',weights,fields)
        conn = np.einsum('i,ijkl->jkl',weights,ad)
        d = partial+conn
        lam,u = np.linalg.eigh(-sum(m@m for m in d))
        profile = (u/np.sqrt(1+.36*lam))@u.conj().T
        result = 0.
        for mu,nu in combinations(range(4),2):
            f = d[mu]@field[nu]-partial[nu]@field[mu]
            result += .5*np.vdot(f,profile@f).real
        return result
    def mixed(h):
        # The two opposite momentum quadruples give equal contributions.
        return sum(np.prod(sign)*evaluate(h*np.array(sign))
                   for sign in product((-1,1),repeat=4))/(32*h**4)
    return (4*mixed(.01)-mixed(.02))/3


class Scattering(unittest.TestCase):
    def test_action_coefficient(self):
        p = np.vstack([np.eye(4,dtype=int)[:3],[-1,-1,-1,0]])
        a = np.array([[.2,.3,.5,.1],[.6,.2,.3,.1],[.7,.4,.1,.2],[.4,.1,.2,.8]])
        c = np.eye(3)[[0,1,0,1]]
        direct = projected_action(p,a,c)
        terms = contact(p,a,c)
        print('contact',terms,'direct',direct)
        self.assertGreater(np.min(abs(terms)),1e-5)
        self.assertLess(abs(direct-terms.sum()),1e-7)

    def test_coincident_divided_difference(self):
        b = 5/3
        for x in (0,1,3):
            self.assertAlmostEqual(dd2(x,x,x,b),3/(8*b*b)*(1+x/b)**(-2.5))

    def test_ward_and_gauge(self):
        rng = np.random.default_rng(48)
        worst = 0
        for n in range(24):
            p,a,c = event(rng.uniform(.25,1.6)-1e-8j,rng.uniform(.3,2.8))
            a *= rng.normal(size=(4,1))
            a[:,2] = rng.normal(size=4)
            c = rng.normal(size=(4,3))
            ref = amplitude(p,a,c)
            self.assertLess(abs(amplitude(p,a,c,xi=0)-ref),1e-9)
            for i in range(4):
                v = a.copy()
                v[i] = p[i]
                worst = max(worst,abs(amplitude(p,v,c)))
            for i,j in combinations(range(4),2):
                self.assertLess(abs(current(p,a,i,j,.6,5/3)@(p[i]+p[j])),1e-10)
        print('max Ward residual',worst)
        self.assertLess(worst,1e-9)

    def test_permutations(self):
        p,a,c = event(1.1-1e-8j,.8)
        a[:,2] = [.1,.3,.8,.9]
        ref = amplitude(p,a,c)
        for perm in permutations(range(4)):
            i = list(perm)
            self.assertLess(abs(ref-amplitude(p[i],a[i],c[i])),1e-10)

    def test_missing_contact(self):
        p,a,c = event(.4,.8)
        a[0] = p[0]
        self.assertGreater(abs(exchange(p,a,c).sum()),.1)
        self.assertLess(abs(amplitude(p,a,c)),1e-12)

    def test_forward_limits(self):
        for energy in (.4,1.,1.2,2.):
            for lip in (-1,1):
                e = energy + lip*1e-9j
                p,a,c = event(e,0)
                u = 4*.6*e**2/(5/3)
                parallel = (1-u/4)**2*np.sqrt(1-u)+(1+u/4)**2*np.sqrt(1+u)
                perpendicular = 1/np.sqrt(1-u)+1/np.sqrt(1+u)
                self.assertLess(abs(amplitude(p,a,c)-parallel),1e-10)
                a[[1,3]] = [0,0,1,0]
                self.assertLess(abs(amplitude(p,a,c)-perpendicular),1e-10)
                if energy>1:
                    self.assertLess(parallel.imag*perpendicular.imag,0)

    def test_local_forward_limit(self):
        p,a,c = event(.75,0)
        self.assertAlmostEqual(amplitude(p,a,c,s=0),2)
        a[[1,3]] = [0,0,1,0]
        self.assertAlmostEqual(amplitude(p,a,c,s=0),2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
