import unittest
import numpy as np
from inertia import forced, local_match, spectrum
from saturable import stationary, kinetic, response


class Inertia(unittest.TestCase):
    def test_projected_spectrum_against_dense(self):
        u = np.random.default_rng(42).random((4,4,4))
        u /= np.linalg.norm(u)
        k = np.array([kinetic(x.reshape(u.shape)).ravel() for x in np.eye(u.size)])
        proj = np.eye(u.size)-np.outer(u,u)
        p = u.ravel()**2
        for plus in (False,True):
            d = .06-response(p,30,100)-2*plus*30*p/(1+100*p)**2
            h = proj@(k+np.diag(d))@proj+4*np.outer(u,u)
            eig = spectrum(u,-.06,30,100,plus)
            np.testing.assert_allclose(eig[:4],np.linalg.eigvalsh(h)[:4],atol=1e-10)
            self.assertLess(eig[-1],1e-9)

    def test_initial_response(self):
        u,_,_ = stationary((32,16,16),30,100)
        c = (u*np.roll(u,1,0)).sum()/3
        expected = c+((len(u)-1)**2-1)*(u[0]*u[-1]).sum()/3
        f = .002
        a,b = [next(forced(u,force,.125,1)) for force in (-f,f)]
        self.assertAlmostEqual((b[1]-a[1])/f,expected,delta=2e-5)
        self.assertLess(abs(b[2]),1e-8)
        self.assertLess(abs(b[3]),1e-10)

    def test_core_comparison(self):
        u,_,_ = stationary((16,)*3,30,100)
        v = 2j*np.roll(u,7,axis=1)
        mass,ref,coherent,fit = local_match(v,u)
        self.assertAlmostEqual(mass,4*ref)
        self.assertAlmostEqual(coherent,1)
        self.assertAlmostEqual(fit,1)
        v[::2] *= -1
        self.assertLess(local_match(v,u)[2],.1)
        self.assertAlmostEqual(local_match(v,u)[3],1)

    def test_uniform_threshold(self):
        for n,rho,unstable in [(8,1/512,False),(16,1/4096,False),(16,1/512,True)]:
            p = 1e-7
            slope = (response(rho+p,30,100)-response(rho-p,30,100))/(2*p)
            self.assertEqual(2*rho*slope>(1-np.cos(2*np.pi/n))/3,unstable)


if __name__ == '__main__':
    unittest.main()
