import csv
import unittest
import numpy as np
from branch_motion import density,impulse,JOBS
from branch_stability import projected,CASES
from shape_law import functional,initial


def data(name):
    with open('docs/branch_'+name+'.csv') as f:
        return list(csv.DictReader(f))


class LowerBranch(unittest.TestCase):
    def test_projector(self):
        z = initial(12,5,1)
        for remove in (False,True):
            op,q,H = projected(z,.9,.5,remove)
            self.assertEqual(q.shape[1],6 if remove else 3)
            np.testing.assert_allclose(q.T@q,np.eye(q.shape[1]),atol=1e-12)
            x,y = np.random.default_rng(6).normal(size=(2,H.shape[0]))
            self.assertAlmostEqual(x@(op@y),y@(op@x),places=8)
            np.testing.assert_allclose(op@q[:,0],q[:,0],atol=1e-11)
            x -= q@(q.T@x)
            self.assertAlmostEqual(x@(op@x),x@(H@x),places=7)

    def test_impulse(self):
        z = initial(12,5,1)
        h = .6
        phase = np.exp(1j*np.random.default_rng(48).normal(size=z.shape[1:]))
        for p in (.9,1.):
            v = impulse(z,h,.05,8,p)
            np.testing.assert_allclose((z.conj()*v).sum(0),0,atol=1e-12)
            np.testing.assert_allclose(impulse(z*phase,h,.05,8,p),v*phase,atol=1e-12)
            e = sum(functional(z,p,h)[0][:2])
            self.assertAlmostEqual(density(z,v,h,p).sum(),1.05*e,places=9)

    def test_modes(self):
        for name in ('internal','stability'):
            rows = data(name)
            self.assertCountEqual([(int(r['n']),float(r['p']),int(r['sign']),float(r['angle']))
                                   for r in rows],
                                  [(*c,a) for c in CASES for a in (.0005,.001,.005,.02)])
            for r in rows:
                self.assertEqual((r['q'],r['q_minus'],r['q_plus']),('1','1','1'))
                self.assertLess(float(r['residual']),1e-6)
                if name=='internal':
                    self.assertGreater(float(r['scaled']),0)
                    if r['angle']=='0.0005':
                        np.testing.assert_allclose(float(r['curvature']),float(r['eigenvalue']),rtol=.001)

    def test_trajectories(self):
        for name,steps in [('motion',17),('long',49)]:
            rows = data(name)
            self.assertEqual(len(rows),steps*(len(JOBS) if name=='motion' else 4))
            for i,r in enumerate(rows):
                self.assertEqual(float(r['t']),2*(i%steps))
                self.assertLess(float(r['max_drift']),.001)
                self.assertEqual(r['q'],'1')
                self.assertTrue(.0<float(r['core'])<=1)
                self.assertTrue(.0<float(r['similarity'])<=1+1e-12)


if __name__=='__main__':
    unittest.main()
