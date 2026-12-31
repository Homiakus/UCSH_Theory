import unittest
import numpy as np
from local_links import exact, sweep, observables, control


class LinkTests(unittest.TestCase):
    def test_projectors(self):
        for j in (0,1,2):
            h, psi = exact(4,.3,j)
            vals = np.linalg.eigvalsh(h)
            np.testing.assert_allclose(h@psi,0,atol=1e-12)
            self.assertAlmostEqual(vals[0],0)
            self.assertGreater(vals[1],1e-6)
            if j==0:
                self.assertAlmostEqual(vals[1],1)

    def test_single_pair_balance(self):
        h, psi = exact(4,.7,1.3)
        p = psi**2
        # The similarity-transformed generator has invariant row measure p.
        q = -h*psi[None,:]/psi[:,None]
        np.testing.assert_allclose(q.sum(1),0,atol=1e-12)
        np.testing.assert_allclose(p@q,0,atol=1e-12)
        np.testing.assert_allclose(p[:,None]*q,p[None,:]*q.T,atol=1e-12)
        for k in range(len(p)):
            for l in np.flatnonzero(q[k]>0):
                self.assertEqual((k^int(l)).bit_count(),1)
                self.assertAlmostEqual(q[k,l],p[l]/(p[l]+p[k]))

    def test_conditional_four_vertices(self):
        for j in (0, .5, 2):
            _, psi = exact(4,1,j)
            i,k = np.triu_indices(4,1)
            p = total = 0.
            for code, prob in enumerate(psi**2):
                if code.bit_count()!=3:
                    continue
                b = np.zeros((4,4), bool)
                b[i,k] = (code >> np.arange(6)) & 1
                if observables(b|b.T)[3]==1:
                    p += prob
                total += prob
            self.assertAlmostEqual(p/total,(3*np.exp(j)+1)/(3*np.exp(j)+2))

    def test_sample(self):
        rng = np.random.default_rng(42)
        b = np.zeros((4,4),bool)
        _, psi = exact(4,.5,1)
        mean = psi**2 @ np.array([k.bit_count() for k in range(64)])
        draws = []
        for _ in range(2000):
            b = sweep(b,.5,1,rng)
            draws.append(b.sum()/2)
        self.assertAlmostEqual(np.mean(draws),mean,delta=.06)

    def test_disjoint_rounds(self):
        from check_link_regime import rounds
        hits = np.zeros((12,12), int)
        for i,k in rounds(np.arange(12)):
            self.assertEqual(len(set(i)|set(k)),12)
            hits[i,k] += 1
        np.testing.assert_array_equal(hits+hits.T,1-np.eye(12))

    def test_control(self):
        rng = np.random.default_rng(31)
        for m in (0,12,30,45):
            b = control(10,m,rng)
            self.assertEqual(b.sum(),2*m)
            self.assertFalse(b.diagonal().any())
            np.testing.assert_array_equal(b,b.T)
        self.assertEqual(observables(np.zeros((8,8),bool))[3],8)


if __name__ == '__main__':
    unittest.main()
