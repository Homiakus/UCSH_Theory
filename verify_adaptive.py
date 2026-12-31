import unittest
import numpy as np
from adaptive_geometry import network, circulation, step, dimensions, curve, span, lap, SCALES
from information_geometry import spectrum
from irreversible import analyze


class AdaptiveTests(unittest.TestCase):
    def test_projected_current(self):
        w, a = network(32, 7)
        k = circulation(w, a)
        np.testing.assert_allclose(k.sum(1), 0, atol=1e-12)
        np.testing.assert_allclose(k, -k.T, atol=1e-12)
        self.assertTrue(np.all(abs(k) <= .800001*w))
        f = analyze(w+k)
        np.testing.assert_allclose(f.laplacian, lap(w), atol=1e-12)
        self.assertGreater(f.production, 0)

    def test_gradient_drive(self):
        w, _ = network(20, 1)
        h = np.arange(len(w))
        np.testing.assert_allclose(step(w, w, h[:, None]-h, 1), w, atol=1e-12)

    def test_evolution(self):
        w0, a = network(32, 1)
        w = w0
        for _ in range(20):
            v = step(w, w0, a, 1)
            np.testing.assert_allclose(v, step(w, w0, -a, 1))
            np.testing.assert_allclose(v, v.T)
            self.assertAlmostEqual(v.sum(), len(w))
            np.testing.assert_array_equal(v > 0, w0 > 0)
            w = v
        self.assertGreater(np.linalg.norm(w-w0), .01)
        np.testing.assert_allclose(step(w0, w0, a, 0), w0)

    def test_thermal_probe(self):
        w, _ = network(16, 4)
        d = curve(w)
        levels = np.maximum(0., np.linalg.eigvalsh(lap(w)))
        levels[0] = 0.
        for i in (3, 40, 61, 100):
            self.assertAlmostEqual(d[i], spectrum(levels, SCALES[i]).dimension)

    def test_plateau_control(self):
        # Heat trace of a Cartesian product of four cycles factors exactly.
        ring = 4*np.sin(np.pi*np.arange(128)/128)**2
        self.assertGreaterEqual(span(4*dimensions(ring)), 2)
        self.assertEqual(span(np.r_[np.full(10, 4.), 0, np.full(10, 4.)]), 9/8)
        self.assertEqual(span(np.zeros(10)), 0)


if __name__ == "__main__":
    unittest.main()
