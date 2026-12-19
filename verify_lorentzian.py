"""Symbolic checks of sections 9-10, plus an independent sphere sum."""
import unittest
from math import exp, fsum
import sympy as sp


class Lorentzian(unittest.TestCase):
    def zero(self, expression):
        self.assertEqual(sp.simplify(expression), 0)

    def test_lapse_before_gauge(self):
        t = sp.Symbol('t', real=True)
        a, n, phi = [sp.Function(x)(t) for x in ('a', 'N', 'phi')]
        c, lam, k = sp.symbols('C Lambda k')
        v = sp.Function('V')(phi)
        dot = lambda x: sp.diff(x, t)
        h = dot(a)/(n*a)
        u = dot(phi)/n
        lag = c*(-6*a*dot(a)**2/n + 6*k*n*a-2*lam*n*a**3) + n*a**3*(u**2/2-v)
        def el(q):
            return sp.diff(lag,q)-dot(sp.diff(lag,dot(q)))
        rho,p = u**2/2+v,u**2/2-v
        self.zero(el(n)/a**3 - 2*c*(3*(h**2+k/a**2)-lam)+rho)
        self.zero(el(a)/(3*n*a**2)-2*c*(2*dot(h)/n+3*h**2+k/a**2-lam)-p)
        self.zero(el(phi)/(n*a**3)+dot(u)/n+3*h*u+sp.diff(v,phi))
        self.zero(dot(a)*el(a)+dot(phi)*el(phi)-n*dot(el(n)))

    def test_closed_de_sitter_turning_point(self):
        t, h = sp.symbols('t h',positive=True)
        eu = sp.cos(h*t)/h
        a = eu.subs(t,sp.I*t)
        self.zero(a-sp.cosh(h*t)/h)
        self.zero(sp.diff(a,t).subs(t,0))
        self.zero(sp.diff(a,t)**2+1-h**2*a**2)
        self.zero(sp.diff(a,t,2)-h**2*a)

    def test_tensor_from_curvature(self):
        # One spatially homogeneous traceless shear on flat spacetime.
        # Build the linearized Riemann tensor, then contract with (-+++).
        from itertools import product
        x = sp.Symbol('x')
        sign = [-1,1,1,1]
        def dd(i,j,k,l):
            return [0,x,-x,0][i] if i==j and k==l==0 else 0
        def r(i,j,k,l):
            return (dd(i,l,j,k)+dd(j,k,i,l)-dd(i,k,j,l)-dd(j,l,i,k))*sp.S.Half
        ric = lambda j,l: sum(sign[i]*r(i,j,i,l) for i in range(4))
        scalar = sum(sign[i]*ric(i,i) for i in range(4))
        ric2 = sum(sign[i]*sign[j]*ric(i,j)**2 for i,j in product(range(4),repeat=2))
        riem2 = sum(sign[i]*sign[j]*sign[k]*sign[l]*r(i,j,k,l)**2
                    for i,j,k,l in product(range(4),repeat=4))
        self.zero(riem2-4*ric2+scalar**2)
        self.zero(riem2-2*ric2+scalar**2/3-x**2)

    def test_tensor_pole(self):
        c, alpha, z, s, r = sp.symbols('C alpha z s r',positive=True)
        t = sp.Symbol('t')
        q = sp.Function('q')(t)
        vel, acc = sp.diff(q,t),sp.diff(q,t,2)
        lag = c*vel**2/2+alpha*acc**2
        eq = -sp.diff(sp.diff(lag,vel),t)+sp.diff(sp.diff(lag,acc),t,2)
        self.zero(eq+c*acc-2*alpha*sp.diff(q,t,4))
        pole = -c/(2*alpha)
        self.zero(1/(c*z+2*alpha*z**2)-(1/z-1/(z-pole))/c)
        self.zero(pole.subs({c:r/(96*sp.pi**2*s),alpha:r/(320*sp.pi**2)})+5/(3*s))

    def test_filters(self):
        u = sp.Symbol('u',nonnegative=True)
        f = (1-u/2)*sp.exp(-u)
        g = u*(3-u)*sp.exp(-u)/2
        for profile in (f,g):
            self.zero(sp.integrate(u*profile,(u,0,sp.oo)))
            self.zero(sp.integrate(profile,(u,0,sp.oo))-sp.S.Half)
        self.zero(g.subs(u,0))
        self.zero(sp.diff(g,u).subs(u,0)-sp.Rational(3,2))
        self.zero(f.subs(u,0)-1)

    def test_filter_on_sphere(self):
        # Unit S4. Remove the shared A2/(2s) contribution.
        errors = []
        for s in (.02,.01,.005,.0025):
            def terms():
                for n in range(2,300):
                    u = s*n*n
                    yield 4*(n**3-n)/3*u*(3-u)*exp(-u)/2
            errors.append(abs(fsum(terms())+1/(3*s)))
        print('S4 residuals for g:',errors)
        self.assertLess(errors[-1],errors[0]/7)
        self.assertLess(errors[-1],.0002)


if __name__ == '__main__':
    unittest.main(verbosity=2)
