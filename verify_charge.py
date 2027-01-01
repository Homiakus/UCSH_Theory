import unittest
import numpy as np
from itertools import combinations
from charge_scan import axial, inertia, unit
from fidelity_energy import reconstruct, square, fidelity, functional
from charge_quench import experiment
from hopf import degree


class Charge(unittest.TestCase):
    def test_six_fidelities(self):
        rng = np.random.default_rng(42)
        v = unit(rng.normal(size=(2,10,10,10))+1j*rng.normal(size=(2,10,10,10)))
        for u in (v,axial(20,3)):
            np.testing.assert_allclose(reconstruct(u),functional(u,grad=False)[:2],
                                       rtol=2e-12)

    def test_edges_are_insufficient(self):
        north,south = np.eye(2)
        east,west = (north+south)/np.sqrt(2),(north-south)/np.sqrt(2)
        a,b = [np.array([fidelity(x,y) for x,y in combinations(ring,2)])
               for ring in [(north,east,north,east),(north,east,south,west)]]
        ids = [0,3,5,2]
        np.testing.assert_allclose(a[ids],b[ids])
        self.assertAlmostEqual(square(a),0,places=6)
        self.assertAlmostEqual(square(b),np.pi**2,places=5)

    def test_orientation(self):
        u = axial(24,3)
        self.assertEqual(degree(u),3)
        self.assertEqual(degree(u[:,::-1]),-3)
        np.testing.assert_allclose(reconstruct(u),reconstruct(u[:,::-1]))

    def test_translation_tensor(self):
        u = axial(20,2)
        m = inertia(u,1)
        self.assertGreater(np.linalg.eigvalsh(m).min(),0)
        np.testing.assert_allclose(inertia(u.swapaxes(1,2),1),
                                   m[[1,0,2]][:,[1,0,2]],atol=1e-10)
        np.testing.assert_allclose(inertia(u,.5),m*.5)

    def test_uniform_start(self):
        rows = list(experiment(0,5,.125,12,6))
        self.assertEqual(rows[0][10:12],(0,0))
        self.assertEqual(rows[-1][10:12],(0,0))
        self.assertLess(rows[-1][6],.01)


if __name__ == '__main__':
    unittest.main()
