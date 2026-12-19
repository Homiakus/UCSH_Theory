"""Sections 15-16: independent half-line, spectral and gauge tests."""
import unittest
from itertools import permutations
import mpmath as mp
import numpy as np
import sympy as sp


def boundary_fd(x,b,r,n):
    # Schur complement of lumped linear elements on [0,L], Dirichlet at L.
    k = (x+b)**.5
    h = 15/(k*n)
    edge = 1/h
    interior = 2*edge + h*k*k
    pivot = interior
    for _ in range(n-2):
        pivot = interior-edge**2/pivot
    return 1/(edge+h*k*k/2+r-edge**2/pivot)


def dot2(p,a,q,c):
    # Half the contraction (p wedge a):(q wedge c).
    return (p@q)*(a@c)-(p@c)*(a@q)


def vertex(p,a,s=.6,b=5/3,include_variation=True):
    roots = np.sqrt(1+s*np.sum(p*p,axis=1)/b)
    val = 0.
    for i,j,k in ((0,1,2),(1,2,0),(2,0,1)):
        val += dot2(p[i],a[i],a[j],a[k])/roots[i]
        if include_variation:
            dd = -1/(b*roots[j]*roots[k]*(roots[j]+roots[k]))
            val -= s*dd*((p[k]-p[j])@a[i])*dot2(p[j],a[j],p[k],a[k])
    return val


class Extension(unittest.TestCase):
    def test_half_line(self):
        for b in (5/6,5/3):
            for r in (0,b**.5,3):
                for x in (.01,1,30):
                    target = 1/((x+b)**.5+r)
                    errors = [abs(boundary_fd(x,b,r,n)/target-1) for n in (128,256,512)]
                    self.assertLess(errors[-1],.00011)
                    self.assertLess(errors[-1],errors[0]/15)

    def test_robin_spectrum(self):
        with mp.workdps(42):
            for b in (mp.mpf(5)/6,mp.mpf(5)/3):
                for r in (mp.mpf(0),mp.sqrt(b),mp.mpf(3)):
                    for x in (mp.mpf('.1'),mp.mpf('10'),mp.mpc(-2,1)):
                        integrand = lambda k: 2*k*k/(mp.pi*(k*k+r*r)*(k*k+x+b))
                        v = mp.quad(integrand,[0,1,mp.inf])
                        self.assertLess(abs(v-1/(mp.sqrt(x+b)+r)),mp.mpf('1e-36'))
                        if r == mp.sqrt(b):
                            self.assertLess(abs(1/x+v/r-mp.sqrt(1+x/b)/x),mp.mpf('1e-36'))

    def test_slope_preserving_family(self):
        x,b,r = sp.symbols('x b r',positive=True)
        w = (sp.sqrt(b)+r)/(2*b)
        q = 1/(1+x*w/(sp.sqrt(x+b)+r))
        self.assertEqual(sp.simplify(q.subs(x,0)),1)
        self.assertEqual(sp.simplify(sp.diff(q,x).subs(x,0)+1/(2*b)),0)
        self.assertEqual(sp.simplify(q.subs(r,sp.sqrt(b))-1/sp.sqrt(1+x/b)),0)

    def test_propagator_zero_threshold(self):
        # xD(x) at the threshold and the massless end have opposite signs for r<sqrt(b).
        for r in (.25,.75,1.,2.):
            w = (1+r)/2
            self.assertEqual(1-w/r<0,r<1)
            if r<1:
                y = (np.sqrt(2-r*r)-1)/(1+r)
                x = y*y-1
                self.assertAlmostEqual(1/x+w/(np.sqrt(1+x)+r),0)

    def test_ward_symbolic(self):
        # p1=-p2-p3; non-collinear generic momenta span a plane.
        u,v,w = sp.symbols('u v w')
        q = sp.Matrix([u,0,0,0])
        r = sp.Matrix([v,w,0,0])
        p = -q-r
        a = sp.Matrix(sp.symbols('a:4'))
        c = sp.Matrix(sp.symbols('c:4'))
        Q,R = sp.symbols('Q R')
        def wedge(x,y):
            return x*y.T-y*x.T
        pair = lambda x,y: sp.trace(x.T*y)/2
        cross = pair(wedge(q,a),wedge(r,c))
        direct = Q*pair(wedge(q,a),wedge(c,p))+R*pair(wedge(r,c),wedge(p,a))
        target = Q*pair(wedge(q,a),wedge(q,c))-R*pair(wedge(r,a),wedge(r,c))
        self.assertEqual(sp.expand(direct-target-(Q-R)*cross),0)
        self.assertEqual(sp.expand(p.dot(r-q)-q.dot(q)+r.dot(r)),0)

    def test_off_shell_vertex(self):
        rng = np.random.default_rng(47)
        for i in range(100):
            q,r = rng.normal(size=(2,4))
            if i==0:
                q,r = np.eye(4)[:2]
            if i==1:
                q = np.zeros(4)
            p = np.array([-q-r,q,r])
            a = rng.normal(size=(3,4))
            ref = vertex(p,a)
            for perm in permutations(range(3)):
                ix = list(perm)
                sign = (-1)**sum(i>j for n,i in enumerate(ix) for j in ix[n+1:])
                self.assertAlmostEqual(vertex(p[ix],a[ix]),sign*ref,places=10)
            for j in range(3):
                m,v = np.roll(p,-j,axis=0),np.roll(a,-j,axis=0)
                v[0] = m[0]
                def inverse(k):
                    return dot2(k,v[1],k,v[2])/np.sqrt(1+.6*(k@k)/(5/3))
                self.assertAlmostEqual(vertex(m,v),inverse(m[1])-inverse(m[2]),places=10)

    def test_vertex_from_action(self):
        # Independent SU(2) Fourier projection. Adjoint action is the cross product.
        p = np.array([[-1,-2,0,0],[1,0,0,0],[0,2,0,0]])
        a = np.array([[.2,.3,.1,0],[.3,-.1,.5,.4],[.7,.4,-.6,.3]])
        modes = np.vstack([p,-p])
        waves = a[:,:,None]*np.eye(3)[:,None,:]*np.array([1j,1,1])[:,None,None]
        fields = np.concatenate([waves,waves.conj()])
        index = {tuple(m):i for i,m in enumerate(modes)}
        adjoint = np.zeros((4,18,18),complex)
        for i,k in enumerate(modes):
            for j,l in enumerate(modes):
                n = index.get(tuple(k-l))
                if n is not None:
                    for mu in range(4):
                        adjoint[mu,3*i:3*i+3,3*j:3*j+3] = np.cross(
                            fields[n,mu],np.eye(3)).T
        partial = np.array([np.diag(1j*np.repeat(modes[:,mu],3)) for mu in range(4)])
        def action(t):
            d = partial+t*adjoint
            lap = -sum(m@m for m in d)
            eig,u = np.linalg.eigh(lap)
            q = (u/np.sqrt(1+.6*eig/(5/3)))@u.conj().T
            total = 0.
            for mu in range(4):
                for nu in range(mu):
                    am,an = fields[:,mu].ravel(),fields[:,nu].ravel()
                    f = t*(partial[mu]@an-partial[nu]@am)+t*t*adjoint[mu]@an
                    total += .5*np.vdot(f,q@f).real
            return total
        def cubic(t):
            return (action(t)-action(-t))/(2*t**3)
        estimate = (4*cubic(.001)-cubic(.002))/3
        # The first wave has phase i; the opposite triad adds its conjugate.
        self.assertGreater(abs(estimate),.01)
        self.assertAlmostEqual(estimate,-2*vertex(p,a),places=8)

    def test_missing_vertex_term(self):
        q,r = np.eye(4)[0],2*np.eye(4)[1]
        p = np.array([-q-r,q,r])
        a = np.array([p[0],r,q])
        self.assertGreater(abs(vertex(p,a,include_variation=False)-vertex(p,a)),.1)
        self.assertAlmostEqual(vertex(p,a),0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
