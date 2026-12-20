"""Section 19. Fixed colors, ordered transverse basis xx, xy, yx, yy."""
import unittest
from itertools import product

import mpmath as mp
import numpy as np

from scattering import amplitude, event

D = np.array([1., 0., 0., 1.])
W = np.array([0., 1., -1., 0.])
DD, WW = np.outer(D, D), np.outer(W, W)


def forward_cut(u, weight=0.):
    """Upper lip of 1-u. Weight multiplies the independent W channel."""
    if u <= 1 or weight < 0:
        raise ValueError("require u > 1 and nonnegative weight")
    r = np.sqrt(u-1)
    return (1-u/4)**2*r*DD + (weight-1)/r*WW


class ForwardTests(unittest.TestCase):
    def test_entire_block(self):
        for u in (1.04, 1.44, 4., 6.):
            for sign in (-1, 1):
                p, _, c = event(np.sqrt(u/1.44)-sign*1e-11j, 0)
                t = np.array([amplitude(p, np.eye(4)[list(i)], c)
                              for i in product((1, 2), repeat=4)]).reshape(4, 4)
                np.testing.assert_allclose((t-t.conj().T)/(2j),
                                           sign*forward_cut(u), atol=5e-9, rtol=0)

    def test_threshold_weight(self):
        for u in (1.01, 1.44, 4., 9.):
            for weight in (0., .99, 1., 1.2):
                eig = np.linalg.eigvalsh(forward_cut(u, weight))
                self.assertEqual(eig.min() >= -1e-12, weight >= 1)
                self.assertAlmostEqual(W@forward_cut(u, weight)@W,
                                       4*(weight-1)/np.sqrt(u-1))

    def test_spectral_integral(self):
        # t=1+x^2 removes the threshold singularity.
        with mp.workdps(40):
            for z in (-2, 0, .8, mp.mpc(1.44, -.1), mp.mpc(2, .2)):
                integral = mp.quad(lambda x: 2/mp.pi/(1+x*x-z),
                                   [0, .65, 1, mp.inf])
                self.assertLess(abs(integral-1/mp.sqrt(1-z)), mp.mpf('1e-28'))

    def test_independent_transition_defect(self):
        for u in (1.44, 4., 6.):
            for weight in (.25, 1., 3.):
                transition = np.sqrt(2*weight/np.sqrt(u-1))*W
                defect = 2*forward_cut(u, weight)-np.outer(transition, transition)
                np.testing.assert_allclose(defect, 2*forward_cut(u), atol=1e-13)
                self.assertLess(W@defect@W, 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
