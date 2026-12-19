"""Direct S1 x S3 spectral sums. No Poisson resummation in the evaluator."""
from math import ceil, sqrt, exp, fsum, pi
import unittest


def spectral(a, b, delta, s, mass=0, cutoff=52, weight=.5):
    # Symmetric time window |n+delta| <= N. Both signs of the spatial
    # eigenvalue and both copies are included in the degeneracy.
    nmax = ceil(b*sqrt(cutoff/s))
    kmax = ceil(a*sqrt(cutoff/s))
    def terms():
        for n in range(-nmax, nmax+1-int(2*delta)):
            time = ((n+delta)/b)**2
            for k in range(kmax+1):
                u = s*(time + ((k+1.5)/a)**2 + mass**2)
                yield 4*(k+1)*(k+2)*(1-weight*u)*exp(-u)
    return fsum(terms())


class Curved(unittest.TestCase):
    def test_curvature_and_volume(self):
        for a,b in [(1,1), (1.5,.75), (.8,1.25)]:
            for d in (0,.5):
                for s in (.08,.04):
                    with self.subTest(a=a,b=b,d=d,s=s):
                        target = -pi*a*b/4
                        direct = spectral(a,b,d,s)
                        refined = spectral(a,b,d,s,cutoff=80)
                        self.assertAlmostEqual(s*direct,target,places=10)
                        self.assertAlmostEqual(s*refined,s*direct,places=11)
                        raw = spectral(a,b,d,s,weight=0)
                        self.assertAlmostEqual(s*s*raw,pi*b*a**3+2*s*target,places=10)

    def test_scale_mixture(self):
        for d in (0,.5):
            s = .05
            mix = (spectral(1,1,d,s/2)+2*spectral(1,1,d,2*s))/3
            self.assertAlmostEqual(s*mix,-pi/4,places=11)

    def test_mass_shift(self):
        for m in (.5,1,2):
            errors = []
            for s in (.008,.004,.002,.001):
                shifted = spectral(1,1,.5,s,m)
                base = spectral(1,1,.5,s)
                raw = spectral(1,1,.5,s,weight=0)
                x = s*m*m
                self.assertAlmostEqual(shifted,exp(-x)*(base-x*raw/2),places=8)
                errors.append(abs(s*shifted+pi/4+pi*m*m/2))
            self.assertLess(errors[-1],errors[0]/6)
            self.assertLess(errors[-1],.04)


if __name__ == '__main__':
    unittest.main(verbosity=2)
