"""UCSH 4.6. Flat Hessians, physical sources, first vertex and local deformations."""
import unittest
from itertools import product
import numpy as np
import sympy as sp
import mpmath as mp


def profile(matrix, b):
    lam, u = np.linalg.eigh(matrix)
    return (u * (1+lam/b)**(-.5)) @ u.T


def derivative(matrix, delta, b):
    lam, u = np.linalg.eigh(matrix)
    r = np.sqrt(1+lam/b)
    divided = -1/(b*r[:,None]*r[None,:]*(r[:,None]+r[None,:]))
    return u @ (divided*(u.T@delta@u)) @ u.T


class Covariant(unittest.TestCase):
    def test_curvature_hessian(self):
        # p=(1,0,0,0). Keep gauge components of an arbitrary symmetric h.
        h = sp.zeros(4)
        for i in range(4):
            for j in range(i,4):
                h[i,j] = h[j,i] = sp.Symbol(f'h{i}{j}')
        def dd(i,j,k,l):
            return -h[i,j] if k == l == 0 else sp.S.Zero
        def R(i,j,k,l):
            return (dd(i,l,j,k)+dd(j,k,i,l)-dd(i,k,j,l)-dd(j,l,i,k))/2
        ric = sp.Matrix(4,4,lambda j,l: sum(R(i,j,i,l) for i in range(4)))
        riem2 = sum(R(*idx)**2 for idx in product(range(4),repeat=4))
        w2 = riem2-2*sum(v*v for v in ric)+ric.trace()**2/3
        block = h[1:,1:]
        tt = block-sp.eye(3)*block.trace()/3
        self.assertEqual(sp.expand(w2-sum(v*v for v in tt)/2),0)
        ein = ric-sp.eye(4)*ric.trace()/2
        self.assertEqual(sp.expand(2*sp.trace(h*ein)-sum(v*v for v in tt)
                                   +2*block.trace()**2/3),0)

    def test_null_sources(self):
        # k=(1,0,0,1), covariant T,J. Conservation fixes the last column.
        a,b,c,d,e,f = sp.symbols('a b c d e f')
        g = sp.diag(-1,1,1,1)
        t = sp.Matrix([[a,b,c,-a],[b,d,e,-b],[c,e,f,-c],[-a,-b,-c,a]])
        j = sp.Matrix([a,b,c,-a])
        self.assertEqual(sp.expand(sp.trace(g*t*g*t)-sp.trace(g*t)**2/2
                                   -(d-f)**2/2-2*e**2),0)
        self.assertEqual(sp.expand((j.T*g*j)[0]-b*b-c*c),0)

    def test_timelike_sources(self):
        a,b,c,d,e,f = sp.symbols('a b c d e f')
        t = sp.Matrix([[a,d,e],[d,b,f],[e,f,c]])
        positive = ((a-b)**2+(b-c)**2+(c-a)**2)/3+2*(d*d+e*e+f*f)
        self.assertEqual(sp.expand(sp.trace(t*t)-sp.trace(t)**2/3-positive),0)
        self.assertEqual(3-sp.Rational(9,2),-sp.Rational(3,2))

    def test_gauge_kernel(self):
        p = sp.Matrix(sp.symbols('p:4'))
        a = sp.Matrix(sp.symbols('a:4'))
        f = p*a.T-a*p.T
        k = p.dot(p)*sp.eye(4)-p*p.T
        self.assertEqual((k*p).applyfunc(sp.expand),sp.zeros(4,1))
        self.assertEqual(sp.expand(sum(t*t for t in f)-2*(a.T*k*a)[0]),0)

    def test_cut_density(self):
        with mp.workdps(50):
            for b in (mp.mpf(5)/6,mp.mpf(5)/3):
                for t in (b/2,2*b,5*b):
                    z = -t+mp.j*mp.mpf('1e-28')
                    density = -mp.im(mp.sqrt(1+z/b)/z)/mp.pi
                    expected = mp.sqrt(max(0,t/b-1))/(mp.pi*t)
                    self.assertLess(abs(density-expected),mp.mpf('1e-25'))

    def test_vertex(self):
        # Noncommuting perturbation with a repeated eigenvalue.
        l = np.diag([1.,1.,4.])
        u = np.array([[1.,2.,-1.],[2.,0.,.5],[-1.,.5,3.]])
        v = np.array([1.,-.6,.4])
        dv = np.array([-.3,.7,.9])
        for b in (5/6,5/3):
            def action(t):
                w = v+t*dv
                return w@profile(l+t*u,b)@w
            d = 2*dv@profile(l,b)@v+v@derivative(l,u,b)@v
            step = 1e-5
            self.assertAlmostEqual((action(step)-action(-step))/(2*step),d,places=8)
            j = np.array([[0.,1.,2.],[-1.,0.,3.],[-2.,-3.,0.]])
            q = profile(l,b)
            np.testing.assert_allclose(derivative(l,j@l-l@j,b),j@q-q@j,atol=1e-13)
            self.assertAlmostEqual(2*(j@v)@q@v+v@derivative(l,j@l-l@j,b)@v,0)

    def test_weyl_vertex(self):
        # P is regular even when one spectral value is zero.
        b = 5/6
        diagonal = np.array([0.,1.,1.,5.])
        l = np.diag(diagonal)
        v = np.arange(16).reshape(4,4)
        v = (v+v.T)/20
        r = np.sqrt(1+diagonal/b)
        a,d = r[:,None],r[None,:]
        divided = (1+a+d)/(b*b*a*d*(a+d)*(1+a)*(1+d))
        def p(t):
            vals,u = np.linalg.eigh(l+t*v)
            roots = np.sqrt(1+vals/b)
            return (u*(-1/(b*roots*(1+roots))))@u.T
        step = 1e-5
        np.testing.assert_allclose((p(step)-p(-step))/(2*step),v*divided,
                                   atol=1e-9,rtol=0)
        np.testing.assert_allclose(np.eye(4)+l@p(0),profile(l,b))

    def test_critical_deformation(self):
        y = sp.Symbol('y')
        critical = 3*sp.sqrt(3)/2
        cubic = y**3-y+1/critical
        self.assertEqual(sp.simplify(cubic-(y-1/sp.sqrt(3))**2*(y+2/sp.sqrt(3))),0)
        self.assertEqual(sp.simplify((1/sp.sqrt(3))**2-1),-sp.Rational(2,3))

    def test_local_deformation(self):
        for c in (-.01,-1.,.01,1.,3.,10.):
            roots = np.roots([1.,0.,-1.,1/c])
            physical = [y for y in roots if y.real>0]
            self.assertEqual(len(physical),1 if c<0 else 2)
            for y in physical:
                z = y*y-1
                self.assertLess(abs(1/np.sqrt(1+z)+c*z),1e-10)
                if c<0:
                    self.assertGreater(z.real,0)
                elif c<1.5*np.sqrt(3):
                    self.assertGreater(abs(z.imag),1e-5)
                else:
                    self.assertTrue(-1<z.real<0)
                    self.assertAlmostEqual(z.imag,0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
