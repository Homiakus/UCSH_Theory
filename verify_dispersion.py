import unittest
import numpy as np
from dispersion import wave, static_terms, functional, SPEEDS
from dispersion_fit import data, compare
from skyrme import initial


class DispersionTests(unittest.TestCase):
    def test_linear_force(self):
        for n in (24,32,40):
            for mode in (1,2,4):
                exact = 2*np.sin(np.pi*mode/n)*n/16
                self.assertAlmostEqual(wave(n,mode),exact,places=8)

    def test_components(self):
        z = initial(16,5,1)
        terms = static_terms(z)
        np.testing.assert_allclose([sum(terms[:3]),sum(terms[3:])],
                                   functional(z,grad=False)[:2])
        for n in (24,40):
            row = np.loadtxt(f'docs/static_terms{n}.csv',delimiter=',',skiprows=1)
            self.assertEqual(row[0],n)
            self.assertAlmostEqual(row[1:].sum(),data(n)[.025]['potential'][0],places=7)

    def test_trajectories(self):
        for n in (24,40):
            rows = data(n)
            self.assertEqual(set(rows),{d*s for d in (1,-1) for s in SPEEDS})
            for a in rows.values():
                np.testing.assert_array_equal(a['t'],np.arange(0,25,2))
                self.assertTrue(np.all(a['q']==1))
                e = a['kinetic']+a['potential']
                self.assertLess(abs(e-e[0]).max()/a['kinetic'][0],.001)

    def test_single_speed_failure(self):
        for n in (24,32,40):
            rows = data(n)
            for s in SPEEDS:
                v,e,p,m,me,r,c,f = compare(rows[s],rows[-s])
                self.assertTrue(0<v<s and .99<f<1)
                self.assertTrue(3<r<3.4 and 1.7<c<1.8)
                k = rows[s]["kinetic"][0]
                self.assertAlmostEqual(np.hypot(e,p*np.sqrt(r))-e,k,places=8)
                if s==.025:
                    self.assertTrue(175<m<181)


if __name__=='__main__':
    unittest.main()
