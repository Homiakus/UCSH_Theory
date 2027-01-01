import unittest
import numpy as np
from packet_tracks import match, residence, scattering
from self_trapping import frames


class Tracks(unittest.TestCase):
    def test_kick_preserves_initial_density(self):
        from kick_tracks import kicks
        rows = list(kicks(4,0,.04))
        self.assertEqual([r[3] for r in rows],[0,-1,1])
        for r in rows:
            self.assertAlmostEqual(r[5],rows[0][5])
            self.assertLessEqual(r[6],r[8]+1e-10)

    def test_translation_and_global_phase(self):
        z = np.eye(4,dtype=complex)/2
        a = list(frames(z,16,.02,.2))
        b = list(frames(1j*np.roll(z,1,axis=0),16,.02,.2))
        np.testing.assert_allclose(a[0][1],z)
        np.testing.assert_allclose(b[-1][1],1j*np.roll(a[-1][1],1,axis=0),atol=1e-12)

    def test_first_exit(self):
        self.assertIsNone(residence(4,0,.04,10)[3])
        row = residence(4,0,.04,40)
        self.assertEqual(row[4],38)
        self.assertAlmostEqual(row[3],31.44)
        self.assertAlmostEqual(row[5],36.72)
        self.assertLess(row[8],.001)

    def test_translation_fit(self):
        z = np.eye(64)[20]
        shift, score = match(.5j*np.roll(z,-3),z)
        self.assertEqual(shift,-3)
        self.assertAlmostEqual(score,.25)

    def test_encounter(self):
        row = scattering(.04,.8,0)
        self.assertGreater(row[5],.9)
        self.assertEqual(row[10:12],(1,-1))
        self.assertTrue(.995 < row[12] <= 1+1e-10)
        self.assertLess(abs(row[13]-row[14]),.002)
        self.assertLess(row[-1],1e-6)


if __name__ == '__main__':
    unittest.main()
