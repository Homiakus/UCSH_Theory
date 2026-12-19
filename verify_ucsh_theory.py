"""Regression tests for UCSH 4.0. Run with python3 verify_ucsh_theory.py."""
import unittest
from itertools import product
from math import sqrt, exp, pi, log, sin, fsum, factorial, e
from fractions import Fraction as F


def adj(a):
    return [[x.conjugate() for x in row] for row in zip(*a)]


def mul(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def plus(a, b):
    return [[x+y for x, y in zip(r, s)] for r, s in zip(a, b)]


def scale(c, a):
    return [[c*x for x in row] for row in a]


def eye(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def cosmology(n, gut=2e16, mp=1.22089e19, gamma=.23753295):
    level = (mp/gut)**6 * exp(4*n)/(4*pi*sqrt(3)*gamma)
    return 3*pi/(level*1.616255e-35**2), sqrt(3)*gamma*gut**2/mp


class Checks(unittest.TestCase):
    def test_fourier_blocks(self):
        eta = [[1,0,0,0],[0,1,0,0],[0,0,-1,0],[0,0,0,-1]]
        for t,x,y,z in product(range(-2,3), repeat=4):
            a = x-1j*y
            b = [[0,0,z,a],[0,0,a.conjugate(),-z],
                 [z,a,0,0],[a.conjugate(),-z,0,0]]
            old = plus(scale(t, eta), b)
            if x or y or z:
                self.assertNotEqual(adj(old), mul(eta, mul(old, eta)))
            d = plus(scale(t, eta), scale(1j,b))
            self.assertEqual(adj(d), mul(eta,mul(d,eta)))
            r = x*x+y*y+z*z
            self.assertEqual(mul(d,d), scale(t*t-r,eye(4)))
            self.assertEqual(plus(mul(adj(d),d),mul(d,adj(d))),
                             scale(2*(t*t+r),eye(4)))

    def test_coisometry(self):
        p = [[1,0,0],[0,1,0]]
        self.assertEqual(mul(p,adj(p)), eye(2))
        self.assertEqual(mul(p,[[0],[0],[1]]), [[0],[0]])
        q = plus(eye(3),scale(-1,mul(adj(p),p)))
        self.assertEqual(mul(q,q),q)
        self.assertEqual(mul(p,q),scale(0,p))

    def test_moments_and_heat(self):
        self.assertEqual([factorial(i)-F(factorial(i+1),2) for i in (1,0)], [0,F(1,2)])
        n = 10000
        points = [(i+.5)/n for i in range(n)]
        self.assertAlmostEqual(fsum(u*(1-u/2)*exp(-u) for u in points)/n, .5/e, places=8)
        for s in (.5,1,2):
            def sums(t):
                return [fsum(j**r*exp(-t*j*j) for j in range(-16,17)) for r in (0,2)]
            a,b = sums(s)
            c,d = sums(pi*pi/s)
            self.assertAlmostEqual(4*(a**4-2*s*b*a**3),8*pi**4/s**3*d*c**3,places=10)

    def test_labels_and_charges(self):
        for k in (3,4,9,64,127):
            self.assertAlmostEqual(fsum(sin(pi*j/k)**2 for j in range(1,k)), k/2)
        for power in (1,3):
            self.assertEqual(sum(w*y**power for w,y in zip(
                (2,-1,-1,6,-3,-3),(-3,-6,0,1,4,-2))),0)

    def test_flow(self):
        c = F(3,7)
        g = 5*c/3
        beta = lambda x: 3*x*x-5*c*x
        self.assertEqual(beta(g),0)
        self.assertLess(beta(g/2),0)
        self.assertGreater(beta(2*g),0)
        self.assertGreater(6*g-5*c,0)

    def test_mass_branches(self):
        x = [1-sqrt(2),1+sqrt(2)/2,1+sqrt(2)/2]
        self.assertAlmostEqual(sum(t*t for t in x)/sum(map(abs,x))**2,.4093647857764432)
        m,u = .51099895,105.6583755
        a = sqrt(m)+sqrt(u)
        roots = [2*a+i*sqrt(6*a*a-3*(m+u)) for i in (-1,1)]
        for r,expected in zip(roots,(3.31736,1776.969)):
            self.assertGreater(r,0)
            self.assertAlmostEqual(r*r,expected,places=3)
            self.assertAlmostEqual((m+u+r*r)/(a+r)**2,2/3)

    def test_input_sensitivity(self):
        n = 981/16
        lam,m = cosmology(n)
        print(f"Conditional Lambda={lam:.8e} m^-2, mass={m:.8e} GeV")
        self.assertAlmostEqual(m/1e13,1.34793187878)
        self.assertAlmostEqual(lam/1e-52,1.1121,delta=.001)
        self.assertAlmostEqual(cosmology(n+1)[0]/lam,exp(-4))
        self.assertAlmostEqual(cosmology(n,4e16)[0]/lam,64)
        self.assertAlmostEqual(cosmology(n,4e16)[1]/m,4)
        b1,b2 = F(41,10),F(-19,6)
        running = log(1.03e15/91.1876)/(2*pi)
        alpha = 5/3*(41.414+b1*running)+41.414+b2*running+9.085
        self.assertAlmostEqual(alpha,137.062,places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
