import csv
import unittest
import numpy as np
from branch_transport import taper,translation,embed,density,H,JOBS,NATIVE,charge
from skyrme import initial
from transport_fit import traces,pairs


class TransportTests(unittest.TestCase):
    def test_embedding(self):
        z = initial(20,6,1)
        u,vac = taper(z)
        v = translation(u)
        np.testing.assert_allclose((v*u.conj()).sum(0),0,atol=1e-13)
        phase = np.exp(1j*np.random.default_rng(8).normal(size=z.shape[1:]))
        np.testing.assert_allclose(translation(u*phase),v*phase,atol=1e-12)
        for n in (20,26):
            a,b = embed(u,v,vac,n)
            self.assertEqual(charge(a)[0],1)
            self.assertAlmostEqual(density(a,b,H).sum(),density(u,v,H).sum(),places=8)
        with self.assertRaises(ValueError):
            embed(u,v,vac,25)

    def test_trajectories(self):
        data = traces()
        self.assertCountEqual(data.keys(),JOBS+NATIVE)
        for key,r in data.items():
            self.assertEqual([x['t'] for x in r],list(range(0,25,2)))
            self.assertTrue(all(x['q']==1 and x['moment']>.1 for x in r))
            self.assertLess(r[-1]['drift'],.001)
            if key[1]=='rest':
                self.assertLess(abs(r[-1]['dx']),.01)
        for kind,s in [('rest',0.),('kick',0.),('move',.2)]:
            e = [data[n,kind,s,.0625][0]['energy'] for n in (32,40,48)]
            np.testing.assert_allclose(e,e[0],atol=1e-8,rtol=0)

    def test_response(self):
        with open('docs/transport_fit.csv') as f:
            for row,saved in zip(pairs(traces()),list(csv.reader(f))[1:],strict=True):
                self.assertEqual(row[1],saved[1])
                np.testing.assert_allclose(row[2:],list(map(float,saved[2:])),atol=1e-9)
                self.assertGreater(row[7],0)


if __name__=='__main__':
    unittest.main()
