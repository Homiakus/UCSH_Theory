import unittest
import numpy as np
from topology import initial, slide, evolve, metrics, lap


class Tests(unittest.TestCase):
    def test_slide_and_form_bound(self):
        b, _ = initial(32, 3, 5)
        rng = np.random.default_rng(42)
        ratio = (3+np.sqrt(5))/2
        for _ in range(60):
            old = b.copy()
            slide(b, np.zeros_like(b), rng)
            np.testing.assert_array_equal(b, b.T)
            self.assertFalse(b.diagonal().any())
            self.assertEqual(int(b.sum()), 96)
            self.assertEqual(int((b ^ old).sum()), 4)
            x, y = lap(old.astype(float)), lap(b.astype(float))
            self.assertGreater(np.linalg.eigvalsh(y)[1], 1e-10)
            for diff in (ratio*x-y, ratio*y-x):
                self.assertGreater(np.linalg.eigvalsh(diff)[0], -1e-10)

    def test_bridge_can_move(self):
        b = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], bool)
        s = np.zeros((3, 3))
        s[2, 1] = 1
        slide(b, s, np.random.default_rng(0))
        self.assertTrue(b[0, 2] and b[1, 2] and not b[0, 1])

    def test_reversal_and_zero(self):
        b, a = initial(32, 6, 3)
        def run(drive, mode):
            return np.array(list(evolve(b, drive, 2, mode)))
        np.testing.assert_array_equal(run(a, 'flow'), run(-a, 'flow'))
        np.testing.assert_array_equal(run(0*a, 'flow'), run(a, 'random'))
        self.assertFalse(np.array_equal(run(a, 'flow'), run(a, 'random')))

    def test_triangle_fraction(self):
        square = np.roll(np.eye(4, dtype=bool), 1, axis=1)
        b = square | square.T
        self.assertEqual(metrics(b, b)[1], 0)
        b[0, 2] = b[2, 0] = True
        self.assertAlmostEqual(metrics(b, b)[1], .75)

    def test_no_move(self):
        with self.assertRaises(ValueError):
            slide(~np.eye(5, dtype=bool), np.zeros((5, 5)), np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
