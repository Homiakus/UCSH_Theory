import csv
from collections import Counter
import unittest
import numpy as np
from adaptive_pair import detect, misses_south, separated, clusters
from hopf_pair import pair, local, energy
from pulse_recheck import selected
from wave_impact import packets, grid


class AdaptiveTests(unittest.TestCase):
    def test_periodic_pair(self):
        u = np.roll(pair(24,5,6),6,axis=1)
        self.assertIsNone(local(u)[0])
        self.assertEqual(detect(u),('P',2))
        phase = np.random.default_rng(42).uniform(-np.pi,np.pi,u.shape[1:])
        self.assertEqual(detect(u*np.exp(1j*phase)),('P',2))
        mask = np.zeros((12,)*3,bool)
        mask[0,0,0] = mask[-1,-1,-1] = True
        self.assertEqual(len(clusters(mask)),1)

    def test_certificates(self):
        u = np.zeros((2,6,6,6),complex)
        u[0] = .6
        u[1] = .8
        self.assertEqual(detect(u)[0],'S')
        u[:,0,0,0] = [0,1]
        self.assertFalse(misses_south(u))
        # Equatorial triangle surrounding the origin cannot pass.
        pts = np.array([[[1,0,0],[0,1,0],[-1,-1,0],[0,0,1]]],float)
        self.assertFalse(separated(pts))
        pts[0,2,2] = .5
        self.assertTrue(separated(pts))

    def test_replay(self):
        counts = Counter()
        with open('docs/pulse_recheck.csv') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),96)
        for (i,key,dt,old),r in zip(selected(),rows,strict=True):
            self.assertEqual((int(r['id']),float(r['dt'])),(i,dt))
            for a,b in zip(old,r['timeline'],strict=True):
                if a=='B':
                    counts[b] += 1
                else:
                    self.assertEqual(a,b)
        self.assertEqual(counts,{'S':716,'B':306})

    def test_impacts(self):
        a,b = packets(24,3,np.pi/2,4)
        c,d = packets(24,3,np.pi/2,-4)
        np.testing.assert_allclose(a,c)
        np.testing.assert_allclose(b,-d)
        self.assertAlmostEqual(energy(a,b),energy(c,d))
        np.testing.assert_allclose((a.conj()*b).sum(0),0,atol=1e-12)
        with open('docs/wave_impact.csv') as f:
            rows = list(csv.DictReader(f))
        for args,r in zip(grid(),rows,strict=True):
            self.assertEqual(args,tuple(float(r[k]) for k in ('dt','shift','phase','boost')))
            self.assertLess(float(r['drift']),.01)
            self.assertEqual(len(r['timeline']),25)
            self.assertTrue(set(r['timeline'])<=set('NS'))
        self.assertEqual([r['timeline'] for r in rows[:42]],[r['timeline'] for r in rows[42:]])


if __name__=='__main__':
    unittest.main()
