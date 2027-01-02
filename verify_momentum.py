import unittest
import numpy as np
from skyrme import initial
from branch_momentum import slopes, split, inner, translation, project, JOBS
from momentum_fit import traces, summary
from transport_fit import traces as reference


class MomentumTests(unittest.TestCase):
    def test_projection(self):
        z = initial(16,6,1)
        rng = np.random.default_rng(123)
        phase = np.exp(1j*rng.normal(size=z.shape[1:]))
        w = project(z,rng.normal(size=z.shape)+1j*rng.normal(size=z.shape))
        for a,b in zip(slopes(z),slopes(z*phase),strict=True):
            np.testing.assert_allclose(b,a*phase,atol=1e-13)
            self.assertAlmostEqual(inner(a,w),inner(b,w*phase))
        p,v,k,res = split(z,w)
        self.assertAlmostEqual(k+res.sum(),inner(w,w)/2)
        np.testing.assert_allclose(split(z,-w)[0],-p)
        for i in range(3):
            t = translation(z,i+1)
            np.testing.assert_allclose(split(z,t)[1],np.eye(3)[i],atol=1e-13)

    def test_budget(self):
        data = traces()
        ref = reference()
        raw = np.genfromtxt('docs/momentum.csv',delimiter=',',names=True)
        self.assertEqual(len(raw),13*len(JOBS))
        for (s,dt),a in data.items():
            self.assertTrue(np.isfinite(a.tolist()).all())
            np.testing.assert_array_equal(a['t'],np.arange(0,25,2))
            k = a['kinetic']
            np.testing.assert_allclose(k,a['transfer']+a['residual'],atol=1e-12,rtol=1e-12)
            self.assertTrue(np.all((0<=a['outside'])&(a['outside']<=a['residual'])))
            total = k+a['potential']
            self.assertLess(abs(total-total[0]).max(),2e-5*k[0]+1e-9)
            if dt==.0625:
                old = ref[32,'native',s,dt]
                for x,key in [(total,'energy'),(a['dx'],'dx')]:
                    np.testing.assert_allclose(x,[r[key] for r in old],atol=1e-7,rtol=0)

    def test_paired_response(self):
        rows = {(s,dt):r for s,dt,*r in summary(traces())}
        for (s,dt),r in rows.items():
            v,me,_,m2,m4,m6,drift,share,res,out,pot,error = r
            self.assertGreater(v,0)
            self.assertLess(m2,m4)
            self.assertLess(m4,m6)
            self.assertLess(drift,.05)
            self.assertLess(abs(error),.06)
            if s==.3:
                self.assertGreater(me/m6,1.05)
                self.assertTrue(94<share<95)
        np.testing.assert_allclose(rows[.2,.0625],rows[.2,.03125],atol=.003,rtol=0)


if __name__=='__main__':
    unittest.main()
