import csv
import unittest
import numpy as np
from shape_law import functional,initial,unit,average
from skyrme import functional as original
from energy_law import response


class ShapeTests(unittest.TestCase):
    def test_linear_endpoint_and_adjoint(self):
        z = initial(14,6,1)
        a,g = functional(z,1,.65)
        b,f = original(z,h=.65)
        np.testing.assert_allclose(a,b,rtol=1e-12)
        np.testing.assert_allclose(g,f,atol=1e-12)
        x,y = np.random.default_rng(5).normal(size=(2,5,6,7))
        self.assertAlmostEqual((average(x,2,0)*y).sum(),(x*average(y,2,0,True)).sum())

    def test_gradient_and_gauge(self):
        rng = np.random.default_rng(5)
        z = initial(14,6,1)
        v = rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)
        phase = np.exp(1j*rng.uniform(-np.pi,np.pi,z.shape[1:]))
        for p in (.7,.75,.8,.9,1.):
            a,g = functional(z,p,.6)
            b,f = functional(z*phase,p,.6)
            np.testing.assert_allclose(a,b,atol=1e-10)
            np.testing.assert_allclose(g*phase,f,atol=1e-10)
            def e(t):
                return sum(functional(unit(z+t*v),p,.6)[0][:2])
            eps = 1e-6
            self.assertAlmostEqual((e(eps)-e(-eps))/(2*eps),np.vdot(v,g).real,delta=1e-5)

    def test_concentration_bound(self):
        # y = kappa |B|, T >= 2 |B|. Check the scalar lower estimate.
        y = np.geomspace(1e-9,1e9,200)
        for p in (.75,.751,.8,.9,1.):
            self.assertTrue(np.all(2*y+response(y*y,p)>=y**(2*p)))
            self.assertTrue(np.all(2*y+response(y*y,p)>=y**1.5))

    def test_free_runs(self):
        with open('docs/shape_law.csv') as f:
            rows = list(csv.DictReader(f))
        self.assertCountEqual([(int(r['n']),float(r['p'])) for r in rows],
                              [(n,p) for n in (24,32,40) for p in (.7,.75,.8,.85,.9,1.)])
        for r in rows:
            self.assertEqual(r['initial_q'],'1')
            if float(r['p'])>=.9:
                self.assertEqual(r['q'],'1')
                self.assertLess(float(r['gradient']),1e-4)
            if float(r['gauge_error'])>1e-8:
                self.assertEqual(r['q'],'')
        with open('docs/shape_controls.csv') as f:
            controls = list(csv.DictReader(f))
        self.assertEqual(len(controls),17)
        self.assertTrue(all(r['initial_q']=='1' for r in controls))


    def test_zoom(self):
        with open("docs/shape_zoom.csv") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),6)
        for r in rows:
            self.assertEqual(r["initial_q"],"1")
            if float(r["p"])==.825:
                self.assertEqual(r["q"],"1")
                self.assertLess(float(r["gradient"]),1e-4)
                self.assertGreater(float(r["min_overlap"]),.85)


if __name__=='__main__':
    unittest.main()
