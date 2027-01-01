import unittest
import numpy as np
from rings import phase, disk, relax, loops, run
from ring_impulse import impulse
from ring_knot import polygon, trefoil, fox, nullity


class RingTest(unittest.TestCase):
    def test_graph(self):
        u = phase(24,disk(24,5,0,1))
        parts,bad = loops(u)
        self.assertEqual((len(parts),bad),(1,0))
        self.assertEqual(fox(polygon(u),1),1)
        self.assertEqual(len(loops(np.roll(u,12,axis=0))[0]),1)
        self.assertEqual(loops(np.ones_like(u)),([],0))

    def test_reverse(self):
        z = relax(phase(32,disk(32,6,0,1)))
        np.testing.assert_allclose(impulse(z),-np.array(impulse(z.conj())))
        a,b = [list(run(v,.5,24))[-1] for v in (z,z.conj())]
        self.assertEqual(a[1:3],(1,0))
        self.assertGreater(a[4],0)
        self.assertAlmostEqual(a[4],-b[4])
        self.assertAlmostEqual(a[10],b[10])
        self.assertLess(abs(a[11]),2e-6)

    def test_pair(self):
        z = phase(32,disk(32,6,-6,1)+disk(32,6,6,-1))
        self.assertEqual(len(loops(z)[0]),2)
        self.assertEqual(impulse(z)[0],0)
        self.assertIsNone(polygon(z))

    def test_colour(self):
        self.assertEqual(nullity(np.ones((3,3),dtype=int)),2)
        p = polygon(trefoil(40))
        self.assertEqual([fox(p,i) for i in (0,1,2)],[2,2,2])


if __name__ == '__main__':
    unittest.main()
