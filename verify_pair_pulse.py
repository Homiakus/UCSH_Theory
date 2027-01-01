import csv
import unittest
import numpy as np
from hopf_pair import energy, pair, motion
from pair_pulse import pulse, classify, grid


class PulseTests(unittest.TestCase):
    def test_initial_data(self):
        for n,dt,e,*p in grid():
            z,v = pulse(n,e,*p)
            self.assertLess(abs(z[1]).max()**2,.5)
            if p[3]==0:
                self.assertEqual(abs(z[1]).max(),0)
            np.testing.assert_allclose((abs(z)**2).sum(0),1,atol=1e-14)
            np.testing.assert_allclose((z.conj()*v).sum(0),0,atol=1e-14)
            self.assertAlmostEqual(energy(z,v),e,places=8)

    def test_symmetry(self):
        z,v = pulse(24,1500,3.5,2.5,0,0,.8)
        for t,u,w,_ in motion(z,v,.125,1):
            for a in (u,w):
                np.testing.assert_allclose(a,a[...,::-1].conj(),atol=1e-12)
        _,v = pulse(24,1500,3.5,2.5,.6,0,.8)
        self.assertGreater(abs(v-v[...,::-1].conj()).max(),.1)

    def test_detector(self):
        z = pair(24,5,6)
        self.assertEqual(classify(z)[0],'pair')
        self.assertEqual(classify(np.roll(z,6,axis=1))[0],'blocked')
        a,b = pulse(24,3600,3.5,2.5,0,.65,.8)
        self.assertEqual(classify(a)[0],'north')
        for t,u,_,_ in motion(a,b,.0625,5):
            pass
        state,peak,edge = classify(u)
        self.assertEqual(state,'zero')
        self.assertAlmostEqual(peak,.801325,places=5)
        self.assertLess(edge,.5)

    def test_scan(self):
        with open('docs/pulse_results.csv') as f:
            data = list(csv.DictReader(f))
        keys = 'energy radius width k tilt node'.split()
        key = lambda r: tuple(float(r[k]) for k in keys)
        for step,count in [(.125,68),(.0625,84)]:
            rows = [r for r in data if float(r['dt'])==step]
            self.assertEqual([key(r) for r in rows],[a[2:] for a in grid()])
            self.assertEqual(sum('!' not in r['timeline'] for r in rows),count)
        finished = [key(r) for r in data if float(r["dt"])<=.0625 and "!" not in r["timeline"]]
        self.assertCountEqual(finished,[a[2:] for a in grid()])
        for r in data:
            if r['timeline'].endswith('!'):
                self.assertGreater(float(r['drift']),.01)
            else:
                self.assertLessEqual(float(r['drift']),.01)
                self.assertEqual(len(r['timeline']),25)
                self.assertTrue(set(r['timeline'])<=set('NBZ'))


if __name__ == '__main__':
    unittest.main()
