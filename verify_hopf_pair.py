import csv
import unittest
import numpy as np
from hopf_pair import pair, local, charge, approach, energy
from pair_cycle import flat_control, finish


class PairTests(unittest.TestCase):
    def test_cut_and_gauge(self):
        z = pair(24,5,6)
        phase = np.exp(2j*np.pi*np.random.default_rng(42).random(z.shape[1:]))
        for u in (z,z*phase):
            self.assertEqual(charge(u)[0],0)
            for i in (-1,0,1):
                self.assertEqual(local(u,i)[:2],(1,-1))
            self.assertEqual(local(u,6)[:2],(None,None))
            self.assertEqual(local(u[:,:,::-1])[:2],(-1,1))

    def test_reversal_and_controls(self):
        z = pair(24,5,6)
        v = approach(z,.45)
        u,w = finish(z,v,.125,1)
        self.assertLess(abs(energy(u,w)/energy(z,v)-1),.002)
        a,b = finish(u,-w,.125,1)
        np.testing.assert_allclose(a,z,atol=1e-12)
        np.testing.assert_allclose(b,-v,atol=1e-12)
        flat,t = flat_control(u,w)
        self.assertEqual(local(flat)[:2],(0,0))
        np.testing.assert_allclose(np.linalg.norm(t,axis=0),np.linalg.norm(w,axis=0),atol=1e-12)
        phase = np.exp(1j*np.arange(24))
        np.testing.assert_allclose(flat_control(u*phase,w*phase)[1],t,atol=1e-12)

    def test_saved_cycles(self):
        with open('docs/pair_cycle.csv') as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data),45)
        self.assertTrue(all(r['global']=='0' for r in data))
        for r in data:
            if float(r['t'])!=16 or not float(r['speed']):
                continue
            self.assertEqual(r['robust'],'1')
            restored = float(r['angle']) or int(r['direction'])==-1
            self.assertEqual((r['left'],r['right']),('1','-1') if restored else ('0','0'))
            if not restored:
                self.assertLess(float(r['peak']),.5)
            if int(r['direction'])==-1:
                self.assertLess(float(r['field_error']),1e-10)
                self.assertLess(float(r['velocity_error']),1e-10)

    def test_matched_controls(self):
        for name,count in [('creation',32),('phase',10)]:
            with open('docs/pair_'+name+'.csv') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),count)
            energies = {}
            for r in rows:
                key = r['dt'],r.get('factor')
                e = float(r['initial_energy'])
                self.assertAlmostEqual(e,energies.setdefault(key,e))
                self.assertLess(float(r['max_drift']),.003)
                self.assertEqual((r['global'],r['robust']),('0','1'))
                found = (float(r['angle_pi'])<=.125 if name=='phase' else
                         r['start']=='reverse' and float(r['factor'])>=1)
                self.assertEqual((r['left'],r['right']),('1','-1') if found else ('0','0'))


if __name__ == '__main__':
    unittest.main()
