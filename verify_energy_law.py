import csv
import unittest
import numpy as np
from energy_law import cost,optimum,profile,response


class EnergyLawTests(unittest.TestCase):
    def test_exact_linear_minimum(self):
        data = profile()
        t,d,w = data
        self.assertTrue(np.all(t*t>=4*d-1e-10))
        for k in (2.25,4.,6.25):
            r = np.sqrt(k*np.sum(w*d)/np.sum(w*t))
            self.assertAlmostEqual(optimum(data,1,k),r,places=5)
            self.assertAlmostEqual(cost(data,r,1,k),r*np.sum(w*t),places=8)

    def test_common_weak_limit_and_boundary(self):
        data = profile()
        radii = np.geomspace(.001,100,121)
        for p in (0.,.3,.5,.749,.75,.751,.8,.9,1.):
            self.assertAlmostEqual(response(1e-8,p)/1e-8,1,places=7)
            values = np.array([cost(data,r,p) for r in radii])
            if p<=.75:
                self.assertTrue(np.all(np.diff(values)>0))
                self.assertIsNone(optimum(data,p))
            else:
                r = optimum(data,p)
                self.assertLessEqual(cost(data,r,p),values.min()+1e-9)
                self.assertLess(cost(data,r,p),min(cost(data,r*d,p) for d in (.9,1.1)))
                self.assertAlmostEqual(optimum(data,p),optimum(profile(128),p),places=5)

    def test_nonconvex_control(self):
        for n in (64,128):
            d = profile(n)
            a,b,c = [cost(d,r,.751) for r in (1.99,2.,2.01)]
            self.assertLess(a+c-2*b,-1e-4)

    def test_independent_spin_derivatives(self):
        # Central differences of the explicit CP1 spin map, not of trace or area.
        def spin(x):
            r = np.linalg.norm(x)
            f = -np.pi*(1-np.sin(np.pi*r/2))
            a = np.cos(f)+1j*x[0]*np.sin(f)/r
            b = (x[1]+1j*x[2])*np.sin(f)/r
            c = 2*a.conjugate()*b
            return np.array([c.real,c.imag,abs(a)**2-abs(b)**2])
        t,d,_ = profile(12)
        nodes = np.polynomial.legendre.leggauss(12)[0]
        for i,j in [(2,3),(4,9),(7,4),(9,7)]:
            u = nodes[j]
            x = (1+nodes[i])/2*np.array([u,np.sqrt(1-u*u),0])
            eps = 1e-6
            jac = np.array([(spin(x+e)-spin(x-e))/(2*eps) for e in eps*np.eye(3)])
            g = jac@jac.T
            self.assertAlmostEqual(np.trace(g),t[i,j],places=5)
            np.testing.assert_allclose((np.trace(g)**2-np.trace(g@g))/2,d[i,j],rtol=1e-7)

    def test_relaxation_records(self):
        with open('docs/energy_scaling.csv') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({(int(r['n']),int(r['q']),float(r['kappa'])) for r in rows},
                         {(n,q,k) for n in (32,40) for q in (1,2) for k in (2.25,4,6.25)})
        for r in rows:
            self.assertEqual((r['degree0'],r['degree1']),(r['q'],r['q']))
            self.assertLess(float(r['gradient']),1e-4)
            self.assertLess(abs(float(r['radius_residual'])),.023)
            self.assertLess(abs(float(r['energy_residual'])),.007)


if __name__=='__main__':
    unittest.main()
