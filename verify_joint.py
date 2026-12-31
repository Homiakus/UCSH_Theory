import itertools
import unittest
import numpy as np
from scipy.sparse.csgraph import connected_components
from joint_geometry import chain, components, switch
from information_locality import evolve, start, cost


def adjacency(b):
    return [set(np.flatnonzero(row)) for row in b]


class JointTests(unittest.TestCase):
    def test_component_bound_and_undo(self):
        for bits in itertools.product((0,1), repeat=6):
            b = np.zeros((5,5),bool)
            b[0,1] = b[2,3] = True
            for edge,flag in zip([(0,3),(1,2),(0,4),(1,4),(2,4),(3,4)],bits):
                b[edge] = flag
            b |= b.T.copy()
            a = adjacency(b)
            c = components(a)
            self.assertEqual(c,connected_components(b,directed=False)[0])
            switch(a,0,1,2,3)
            self.assertLessEqual(abs(components(a)-c),1)
            switch(a,0,2,1,3)
            self.assertEqual(a,adjacency(b))

    def test_zero_penalty_matches_locality(self):
        b = start(32,3)
        x,hits = evolve(b,6,103,10)
        _,y,count = next(chain(b,6,0,103,(10,)))
        np.testing.assert_array_equal(x,y)
        self.assertEqual(hits,count)

    def test_six_vertex_law(self):
        i,j = np.triu_indices(6,1)
        weights = []
        beta,gamma = 1.3,2.1
        for edges in itertools.combinations(range(15),6):
            b = np.zeros((6,6),bool)
            b[i[list(edges)],j[list(edges)]] = True
            b |= b.T.copy()
            if np.all(b.sum(1)==2):
                c = components(adjacency(b))
                weights.append((c,np.exp(-beta*cost(b)-gamma*(c-1))))
        self.assertEqual(len(weights),70)
        p = sum(w for c,w in weights if c==1)/sum(w for _,w in weights)
        self.assertAlmostEqual(p,6/(6+np.exp(3*beta-gamma)))

    def test_clique_merge(self):
        for k in range(2,9):
            b = np.kron(np.eye(2,dtype=bool),~np.eye(k+1,dtype=bool))
            a = adjacency(b)
            switch(a,0,1,k+1,k+2)
            x = np.zeros_like(b)
            for i,row in enumerate(a):
                x[i,list(row)] = True
            self.assertEqual(components(a),1)
            self.assertAlmostEqual(cost(x)-cost(b),6*(k-1)/k)

    def test_sweep(self):
        b = start(32,1)
        for _,x,_ in chain(b,6,9,101,(10,20)):
            np.testing.assert_array_equal(b.sum(1),x.sum(1))
            self.assertFalse(x.diagonal().any())
            np.testing.assert_array_equal(x.T,x)


if __name__ == '__main__':
    unittest.main()
