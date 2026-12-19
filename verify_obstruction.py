"""Exact disk certificates, massive brackets and independent moment controls."""
from fractions import Fraction as Q
from math import factorial
import unittest
import mpmath as mp
from verify_form_factors import coefficient

CENTRES = {
    "Kf": ("-0.4709051958682982","2.9730061533553526"),
    "Af": ("-1.0321731542018999","4.5880971038660520"),
}
RADIUS = Q(1,10**8)
TAIL = Q(200*81**2*5**80,factorial(80))


def disk_bounds(name):
    """Horner in w=z-centre. Store real and imaginary parts as rationals."""
    x,y = map(Q,CENTRES[name])
    if abs(x)+abs(y)+RADIUS >= 20:
        raise ValueError("outside majorant")
    # Track the constant, derivative and absolute bound for order >= 2.
    a = b = c = d = remainder = Q(0)
    for n in range(79,-1,-1):
        t = (-1)**n*coefficient(name,n)
        if n == 1:
            t = 0  # local slope subtraction
        remainder = (abs(x)+abs(y)+RADIUS)*remainder+(abs(c)+abs(d))*RADIUS**2
        c,d = x*c-y*d+a, x*d+y*c+b
        a,b = x*a-y*b+t,x*b+y*a
    return max(abs(c),abs(d))*RADIUS, abs(a)+abs(b)+remainder+TAIL


def massive_value(name, mu, x):
    """Remove only the positive overall exponential; exact Taylor partial sum."""
    result = Q()
    for n in range(79,-1,-1):
        div = n+1 if name == 'Kf' else n+2
        result = coefficient(name,n)*(1-mu/div)-x*result
    return result


class Obstruction(unittest.TestCase):
    def test_complex_disks(self):
        for name in CENTRES:
            linear, rest = disk_bounds(name)
            print(name,'linear lower bound',float(linear),'error bound',float(rest))
            self.assertGreater(linear,rest)
            self.assertGreater(abs(Q(CENTRES[name][1])),RADIUS)

    def test_massive_brackets(self):
        for mu,k,a in [('0.25','2.0890378298','11.2305935820'),
                       ('0.5','1.4853175700','9.0237188259'),
                       ('0.9','0.3263515150','6.1572753798')]:
            for name,left in [('Kf',k),('Af',a)]:
                lo,hi = Q(left),Q(left)+Q(1,10**10)
                self.assertLess(hi,20)
                self.assertGreater(massive_value(name,Q(mu),lo),TAIL)
                self.assertLess(massive_value(name,Q(mu),hi),-TAIL)

    def test_signed_profile(self):
        # h=2f(u)-f(2u). Compute primitives by gamma integrals.
        with mp.workdps(28):
            def h(u):
                return 2*(1-u/2)*mp.exp(-u)-(1-u)*mp.exp(-2*u)
            def primitive(v):
                return (1-v)*mp.exp(-v)-(1-2*v)*mp.exp(-2*v)/4
            def first(v):
                return -v*mp.exp(-v)+v*mp.exp(-2*v)/4
            for v in (0,1,4):
                self.assertAlmostEqual(float(mp.quad(h,[v,mp.inf])),float(primitive(v)))
                self.assertAlmostEqual(float(mp.quad(lambda u:(u-v)*h(u),[v,mp.inf])),
                                       float(first(v)))
            def tensor(x):
                return 24*mp.quad(lambda t:first(x*t*(1-t))/x+
                                   primitive(x*t*(1-t))/4,[0,.5,1])
            self.assertGreater(tensor(1),0)
            self.assertLess(tensor(5),0)
            self.assertAlmostEqual(float(mp.quad(lambda t:mp.mpf(1)/2-
                                   4*mp.sin(t)**2/4,[0,mp.pi/2])),0)

    def test_shifted_moment(self):
        with mp.workdps(30):
            for mu in map(mp.mpf,['0','0.25','1','1.5','2']):
                h = lambda u:(1-(u+mu)/2)*mp.exp(-u-mu)
                self.assertLess(abs(2*mp.quad(h,[0,mp.inf])-(1-mu)*mp.exp(-mu)),mp.mpf('1e-24'))
                self.assertEqual(h(0),(1-mu/2)*mp.exp(-mu))

    def test_positive_continuum(self):
        with mp.workdps(48):
            for name, b in [('Kf',mp.mpf(5)/6),('Af',mp.mpf(5)/3)]:
                slope = coefficient(name,1)
                self.assertLess(abs(1/(2*b)-mp.mpf(slope.numerator)/slope.denominator),mp.mpf('1e-44'))
                for x in [mp.mpf('.01'),b,100*b,mp.mpc(-2,1),mp.mpc(-2,-1)]:
                    spectral = mp.quad(lambda u: 2*u*u/(mp.pi*(1+u*u)*(x+b*(1+u*u))),
                                       [0,1,mp.inf])
                    self.assertLess(abs(1/x+spectral-mp.sqrt(1+x/b)/x),mp.mpf('1e-40'))

    def test_mellin_sum_rule(self):
        # After v=x*t*(1-t), independently integrate the two radial terms.
        with mp.workdps(32):
            angular1 = mp.quad(lambda t:mp.sin(t)**2/4,[0,mp.pi])
            angular2 = mp.quad(lambda t:mp.mpf(1),[0,mp.pi])
            for q in (1,3,7):
                a = mp.quad(lambda y:2*mp.expm1(-q*y*y)/(q*q*y*y),[0,1,mp.inf])
                b = mp.quad(lambda y:2*mp.exp(-q*y*y)/q,[0,1,mp.inf])
                self.assertLess(abs(a*angular1+b*angular2/4),mp.mpf('1e-26'))

    def test_local_slopes(self):
        self.assertEqual(coefficient('Kf',1),Q(3,5))
        self.assertEqual(coefficient('Af',1),Q(3,10))
        for n in range(2,80):
            for name in CENTRES:
                self.assertGreater(coefficient(name,n),0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
