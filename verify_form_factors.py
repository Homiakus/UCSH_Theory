"""Flat-space quadratic form factors. x=s*p_E^2. No complex zero search."""
from fractions import Fraction as Q
from math import factorial
import unittest
import mpmath as mp

# Decimal endpoints are converted directly to exact rationals.
BRACKETS = {
    'Kf': [('2.60563070240', '2.60563070241')],
    'Kg': [('-2.37929246297', '-2.37929246296'),
           ('5.08452803056', '5.08452803057')],
    'Af': [('14.13933553430', '14.13933553431')],
    'Ag': [('19.04262235313', '19.04262235314')],
}


def coefficient(name, n):
    # F(x) = sum (-x)^n a_n. Differentiate before applying the filter.
    a = Q(factorial(n), factorial(2*n+1))
    b = a / (4*n+6)
    if name[0] == 'K':
        c = 12*(n+1)*(a/4-b)
        return c if name == 'Kf' else (1-n)*c
    c = 3*(n+1)*(n+2)*b
    return c if name == 'Af' else -n*c


def certified_sign(name, x):
    if abs(x) > 20:
        raise ValueError('outside tail estimate')
    partial = Q()
    for n in range(79,-1,-1):
        partial = coefficient(name,n)-x*partial
    # a_n <= 4^-n/n!; majorant ratio < 1/2 from n=80.
    tail = Q(200*81**2*5**80, factorial(80))
    if abs(partial) <= tail:
        raise ArithmeticError('sign unresolved')
    return 1 if partial > 0 else -1


def quadrature(name, x):
    def integrand(t):
        v = t*(1-t)
        w = mp.exp(-x*v)
        if name[0] == 'K':
            p = mp.mpf(1)/4-v*(1+x/4)
            return 12*w*(p if name == 'Kf' else p+x*v*(p+mp.mpf(1)/4))
        p = 1-x*v/2
        return 6*v*w*(p if name == 'Af' else x*v*(p+mp.mpf(1)/2))
    return mp.quad(integrand,[0,1])


class FormFactors(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual([coefficient(k,0) for k in BRACKETS],[1,1,1,0])
        self.assertEqual(coefficient('Kf',1),Q(3,5))
        self.assertEqual(coefficient('Kg',1),0)
        self.assertEqual(coefficient('Ag',1),-Q(3,10))

    def test_certified_brackets(self):
        for name, pairs in BRACKETS.items():
            for lo,hi in pairs:
                with self.subTest(name=name,lo=lo):
                    left,right = Q(lo),Q(hi)
                    self.assertEqual(right-left,Q(1,10**11))
                    self.assertEqual(certified_sign(name,left),-certified_sign(name,right))

    def test_independent_integrals(self):
        with mp.workdps(45):
            for name, pairs in BRACKETS.items():
                for pair in pairs:
                    for endpoint in pair:
                        v = quadrature(name,mp.mpf(endpoint))
                        self.assertEqual(mp.sign(v),certified_sign(name,Q(endpoint)))
                for x in (-2,0,1,5,20):
                    val = sum(Q(-x)**n*coefficient(name,n) for n in range(80))
                    self.assertLess(abs(quadrature(name,mp.mpf(x))-
                                        mp.mpf(val.numerator)/val.denominator),mp.mpf('1e-36'))

    def test_reweighted_series(self):
        # Coefficients of exp(y) times each profile, y=x/4.
        from math import comb
        for n in range(20):
            d = (2*n-1)*(2*n+1)*(2*n+3)
            expected = {'Kf':Q(-3*(6*n+1),d),
                        'Kg':Q(-3*(36*n*n-28*n-3),d*(2*n-3)),
                        'Af':Q(-3,d)}
            expected['Ag'] = n*(Q(-3,(2*n-3)*(2*n-1)*(2*n+1))-expected['Af'])
            for name in BRACKETS:
                result = sum(comb(n,j)*factorial(j)*(-4)**j*coefficient(name,j)
                             for j in range(n+1))
                self.assertEqual(result,expected[name])


if __name__ == '__main__':
    unittest.main(verbosity=2)
