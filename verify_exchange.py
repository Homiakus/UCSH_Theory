import itertools
import unittest
import numpy as np
from cycle_exchange import sector, hamiltonian, moves, ramp
from quantum_symmetry import basis, cycle_counts


def full_six():
    """Independent enumeration: valid switches differ in exactly four edge bits."""
    bits, e = basis(6,2)
    graphs = bits[e == 0]
    adj = (graphs[:,None,:] != graphs[None,:,:]).sum(2) == 4
    i,j = np.triu_indices(6,1)
    connected = []
    for row in graphs:
        b = np.eye(6)
        b[i,j] = b[j,i] = row
        connected.append(np.all(np.linalg.matrix_power(b,5)>0))
    p = np.column_stack([np.logical_not(connected), connected]).astype(float)
    p /= np.linalg.norm(p,axis=0)
    return (np.diag(adj.sum(1))-adj)/18, p


class ExchangeTests(unittest.TestCase):
    def test_counts_balance(self):
        for n in range(6,19):
            states, counts, k = sector(n)
            self.assertEqual(sum(counts), cycle_counts(n)[n])
            for i, p in enumerate(states):
                self.assertLessEqual(sum(moves(p).values()),n*(n-3))
                for q, rate in moves(p).items():
                    self.assertEqual(counts[i]*rate, counts[states.index(q)]*moves(q)[p])
            x = np.sqrt(np.array(counts,dtype=float)/sum(counts))
            np.testing.assert_allclose(k@x,0,atol=1e-12)

    def test_full_space(self):
        full, p = full_six()
        states, _, k = sector(6)
        np.testing.assert_allclose(full@p,p@k,atol=1e-12)
        for g in (0., .5, 5.):
            a = full+g*np.diag((p[:,0]>0).astype(float))
            h = hamiltonian(states,k,g)
            e = np.linalg.eigvalsh(a)
            self.assertAlmostEqual(e[0],np.linalg.eigvalsh(h)[0])
            self.assertLessEqual(e[1]-e[0],2/(6*(1-2/5))+1e-12)

    def test_survival_bound(self):
        for n,g in itertools.product((6,12,16),(.5,1.,5.)):
            states, _, k = sector(n)
            i = states.index((n,))
            self.assertAlmostEqual(k[i,i],(n-5)/(2*(n-3)))
            e,u = np.linalg.eigh(hamiltonian(states,k,g))
            lower = 1-k[i,i]/g
            self.assertGreaterEqual(u[i,0]**2,lower-1e-12)
            amp = np.exp(-1j*np.outer(np.arange(20),e))@(u[i]**2)
            self.assertGreaterEqual(min(abs(amp)**2),lower-1e-12)

    def test_ramp_against_direct_integration(self):
        from scipy.integrate import solve_ivp
        states, counts, k = sector(6)
        initial = np.sqrt(np.array(counts,dtype=complex)/sum(counts))
        for power in (1,2):
            ref = solve_ivp(lambda t,y: -1j*hamiltonian(states,k,5*(t/2)**power)@y,
                            (0,2),initial,rtol=1e-11,atol=1e-12)
            psi = ramp(states,counts,k,2,200,power=power)
            self.assertAlmostEqual(np.linalg.norm(psi),1)
            np.testing.assert_allclose(psi,ref.y[:,-1],atol=3e-5)

    def test_monotonic_components(self):
        states, _, k = sector(18)
        means = []
        for g in (0.,.1,.5,1.,2.,5.):
            _,u = np.linalg.eigh(hamiltonian(states,k,g))
            means.append((u[:,0]**2)@list(map(len,states)))
        self.assertTrue(np.all(np.diff(means)<0))


if __name__ == '__main__':
    unittest.main()
