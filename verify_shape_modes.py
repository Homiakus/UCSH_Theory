import csv
import unittest
import numpy as np
from shape_law import initial,functional
from shape_modes import jobs
from shape_hessian import frame,hessian,deform


class ModeTests(unittest.TestCase):
    def test_variation(self):
        z = initial(12,5,1)
        rng = np.random.default_rng(130)
        x,y = rng.normal(size=(2,2*z.shape[1]**3))
        t = x.view(complex).reshape(z.shape[1:])
        np.testing.assert_allclose((z.conj()*frame(z)).sum(0),0,atol=1e-14)
        for p in (.75,.9,1.):
            op = hessian(z,p,.7)
            self.assertAlmostEqual(x@(op@y),y@(op@x),places=8)
            def grad(s):
                u = deform(z,t,s)
                g = functional(u,p,.7)[1]
                return (frame(z).conj()*g).sum(0).ravel().view(float)
            d = 1e-6
            np.testing.assert_allclose(op@x,(grad(d)-grad(-d))/(2*d),atol=1e-6,rtol=1e-8)
            def energy(s):
                return sum(functional(deform(z,t,s),p,.7)[0][:2])
            step = 1e-4
            actual = (energy(step)+energy(-step)-2*energy(0))/step**2
            np.testing.assert_allclose(actual,x@(op@x),rtol=1e-6)

    def test_gauge(self):
        z = initial(12,5,1)
        rng = np.random.default_rng(78)
        phase = np.exp(1j*rng.normal(size=z.shape[1:]))
        x = rng.normal(size=2*phase.size)
        def rotate(y):
            return (phase**2*y.view(complex).reshape(phase.shape)).ravel().view(float)
        np.testing.assert_allclose(hessian(z*phase,.9,.8)@rotate(x),
                                   rotate(hessian(z,.9,.8)@x),atol=1e-10)

    def test_records(self):
        with open('docs/shape_modes.csv') as f:
            rows = list(csv.DictReader(f))
        def key(r):
            return int(r['n']),int(r['length']),float(r['p'])
        self.assertCountEqual([(key(r),float(r['angle'])) for r in rows],
                              [(j,a) for j in jobs() for a in (.001,.01,.05)])
        for r in rows:
            self.assertEqual((r['q_minus'],r['q'],r['q_plus']),('1','1','1'))
            self.assertLess(float(r['residual']),1e-5*abs(float(r['eigenvalue'])))
            if float(r['angle'])==.001:
                np.testing.assert_allclose(float(r['curvature']),float(r['eigenvalue']),rtol=.002)
            if int(r['length'])==16:
                self.assertLess(float(r['delta_minus']),0)
                self.assertLess(float(r['delta_plus']),0)
        with open('docs/shape_branches.csv') as f:
            end = list(csv.DictReader(f))
        self.assertCountEqual([(key(r),int(r['sign'])) for r in end],
                              [(j,a) for j in jobs() if j[1]==16 for a in (-1,1)])
        energy = {key(r):float(r['energy']) for r in rows}
        for r in end:
            self.assertLess(float(r['energy']),energy[key(r)])


if __name__=='__main__':
    unittest.main()
