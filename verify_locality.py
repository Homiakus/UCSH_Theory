import unittest
import numpy as np
from scipy.spatial.distance import jensenshannon
from information_locality import cost, coefficients, delta, evolve, measure, start


class LocalityTests(unittest.TestCase):
    def test_information_cost(self):
        for seed in range(3):
            b = start(16, seed)
            total = sum(jensenshannon(b[i].astype(float), b[j].astype(float), base=2)**2
                        for i,j in np.argwhere(np.triu(b, 1)))
            self.assertAlmostEqual(cost(b), total)

    def test_every_switch_on_small_graphs(self):
        i,j = np.triu_indices(5,1)
        for mask in range(1 << len(i)):
            b = np.zeros((5,5),bool)
            b[i,j] = b[j,i] = (mask >> np.arange(len(i))) & 1
            w = coefficients(b)
            adj = [set(np.flatnonzero(row)) for row in b]
            for a,c,d,e in [(0,1,2,3)]:
                if not (b[a,c] and b[d,e]) or b[a,d] or b[c,e]:
                    continue
                new = b.copy()
                new[a,c] = new[c,a] = new[d,e] = new[e,d] = False
                new[a,d] = new[d,a] = new[c,e] = new[e,c] = True
                self.assertAlmostEqual(cost(new)-cost(b), delta(adj,w,a,c,d,e))

    def test_degree_and_seed(self):
        b = start(32, 1)
        for beta in (0,12):
            new, hits = evolve(b,beta,10)
            self.assertGreater(hits, 0)
            np.testing.assert_array_equal(new.sum(1), b.sum(1))
            self.assertFalse(new.diagonal().any())
            np.testing.assert_array_equal(new,new.T)
            np.testing.assert_array_equal(new,evolve(b,beta,10)[0])

    def test_disconnected_walk(self):
        b = np.zeros((5,5),bool)
        b[0,1] = b[1,0] = b[2,3] = b[3,2] = True
        obs = measure(b)
        self.assertEqual(obs[1],3)
        np.testing.assert_allclose(obs[7:11],.8*np.sin([1,2,4,8])**2)

    def test_cycle_volume_and_speed(self):
        a = np.roll(np.eye(32,dtype=bool),1,axis=1)
        obs = measure(a|a.T)
        np.testing.assert_allclose(obs[3:7], [3,5,9,17])
        self.assertTrue(np.all(np.array(obs[7:11]) <= [1,2,4,8]))

    def test_clique_minimum_at_degree_two(self):
        triangle = ~np.eye(3,dtype=bool)
        split = np.kron(np.eye(2,dtype=bool),triangle)
        ring = np.roll(np.eye(6,dtype=bool),1,axis=1)
        self.assertAlmostEqual(cost(split),3)
        self.assertAlmostEqual(cost(ring|ring.T),6)

    def test_regular_cost(self):
        b = np.ones((8,8),bool)^np.eye(8,dtype=bool)
        self.assertAlmostEqual(cost(b), 4.)


if __name__ == '__main__':
    unittest.main()
