import unittest
import numpy as np
from collective import alpha, green, kernel, mode, bodies
from collective_pulse import pulse
from saturable import kinetic


class Collective(unittest.TestCase):
    def test_linearization(self):
        for sign in (1,-1):
            for n in (8,16,64):
                *_,w2,pred,observed = mode(n,1/512,sign)
                self.assertEqual(w2<0,n>8 and sign==1)
                self.assertAlmostEqual(pred,observed,delta=8e-6)

    def test_pulse(self):
        row = list(pulse(.2,n=128,duration=128))[-1]
        self.assertAlmostEqual(row[3],row[2],delta=2)
        self.assertGreater(row[4],.45)

    def test_origin_equation(self):
        for mass in (0,np.sqrt(6*alpha(1/512))):
            a,b = green([0,1],mass)
            self.assertAlmostEqual((6+mass**2)*a-6*b,1,places=11)

    def test_torus(self):
        g = np.fft.irfftn(kernel(16))
        rhs = np.full(g.shape,-1/g.size)
        rhs[0,0,0] += 1
        np.testing.assert_allclose(6*kinetic(g),rhs,atol=1e-13)

    def test_tail(self):
        for order in (96,160):
            a,b,c = green([63,64,65],order=order)
            self.assertAlmostEqual(4*np.pi*64*b,1,delta=.0001)
            self.assertAlmostEqual(2*np.pi*64**2*(a-c),1,delta=.0005)

    def test_profiles(self):
        a,b = [row for row in bodies(64,[.9,2]) if row[6]==16]
        for row in (a,b):
            self.assertLess(row[3],1e-9)
            self.assertLess(row[-1],0)
            self.assertAlmostEqual(row[-1]/row[-2],1,delta=.01)
        self.assertGreater(a[-1]/b[-1],1.01)


if __name__ == '__main__':
    unittest.main()
