import csv
from collections import Counter
import unittest
import numpy as np
from adaptive_pair import clusters,detect
from hopf_pair import pair
from pulse_spacing import cases,simulate,pulse
from skyrme import functional


def read(name):
    with open('docs/spacing_'+name+'.csv') as f:
        return list(csv.DictReader(f))


def key(r):
    return int(r['id']),float(r['t'])


class SpacingTests(unittest.TestCase):
    def test_energy(self):
        for n in (24,36,48):
            h = 24/n
            u,v = pulse(n,1500,2.5,1.5,.6,.65,.8,h=h)
            a,b,_,_ = functional(u,h=h,grad=False)
            self.assertAlmostEqual(a+b+2*h**3*np.sum(abs(v)**2),1500,places=8)
            np.testing.assert_allclose((u.conj()*v).sum(0),0,atol=1e-12)

    def test_collar(self):
        mask = np.zeros((24,)*3,bool)
        mask[0,0,0] = mask[-4,0,0] = True
        self.assertEqual(len(clusters(mask,1)),2)
        self.assertEqual(len(clusters(mask,2)),1)
        self.assertEqual(detect(pair(24,5,6),2),('P',2))

    def test_live_snapshot(self):
        case = next(c for c in cases() if c[0]==72)
        row = simulate(case,48,1/32)[0]
        self.assertEqual(row[4],'S')
        self.assertAlmostEqual(row[8],.97644692,places=6)

    def test_coverage(self):
        expected = {(i,t) for i,_,_,times in cases() for t in times}
        self.assertEqual(len(expected),306)
        for name in ('original','24','36','48'):
            rows = read(name)
            self.assertCountEqual(map(key,rows),expected)
            self.assertTrue(all(float(r['drift'])<=.01 for r in rows))
            if name in ('original','24'):
                self.assertEqual({r['state'] for r in rows},{'B'})
        self.assertEqual(Counter(r['state'] for r in rows),{'B':264,'S':23,'Z':19})
        fine = {key(r):r for r in rows}
        ids = {key(r)[0] for r in rows if r['state']!='B' or int(r['raw'])>1}
        control = read('time')
        self.assertCountEqual(map(key,control),[k for k in expected if k[0] in ids])
        for r in control:
            prev = fine[key(r)]
            self.assertEqual(float(r['dt'])*2,float(prev['dt']))
            self.assertEqual(r['state'],prev['state'])
        collars = read('collar')
        self.assertCountEqual([(key(r),r['dt']) for r in collars],
                              [(key(r),r['dt']) for r in rows+control if int(r['fixed'])>1])
        self.assertTrue(all(r['state']=='Z' and r['groups']=='3' for r in collars))


if __name__=='__main__':
    unittest.main()
