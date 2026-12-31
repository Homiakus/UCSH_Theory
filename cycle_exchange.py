"""Quantum two-edge exchange on the permutation-invariant degree-two sector."""
import csv
import math
import sys
from collections import Counter
import numpy as np
from quantum_symmetry import cycle_probe


def partitions(n, minimum=3):
    if n == 0:
        yield ()
    for k in range(minimum, n+1):
        for rest in partitions(n-k, k):
            yield (k,)+rest


def multiplicity(parts):
    denom = math.prod((2*k)**m*math.factorial(m) for k,m in Counter(parts).items())
    return math.factorial(sum(parts))//denom


def moves(parts):
    """Count switches changing the component partition from one labelled graph."""
    out = Counter()
    for i, a in enumerate(parts):
        rest = parts[:i]+parts[i+1:]
        for b in range(3, a//2+1):
            target = tuple(sorted(rest+(b,a-b)))
            out[target] += a//2 if 2*b == a else a
        for j in range(i+1, len(parts)):
            b = parts[j]
            target = tuple(sorted(parts[:i]+parts[i+1:j]+parts[j+1:]+(a+b,)))
            out[target] += 2*a*b
    return out


def sector(n):
    if n < 6:
        raise ValueError("two sectors require at least six vertices")
    states = list(partitions(n))
    ids = {p:i for i,p in enumerate(states)}
    counts = [multiplicity(p) for p in states]
    rate = np.zeros((len(states), len(states)))
    for i,p in enumerate(states):
        for dest, count in moves(p).items():
            rate[i,ids[dest]] = count
    # Similarity transform to normalized uniform orbit vectors.
    kinetic = (np.diag(rate.sum(1))-np.sqrt(rate*rate.T))/(n*(n-3))
    return states, counts, kinetic


def hamiltonian(states, kinetic, penalty):
    return kinetic+np.diag([penalty*(len(p)-1) for p in states])


def ramp(states, counts, kinetic, duration, steps, final=5., power=1):
    """Symmetric split propagation for a power-law ramp of the diagonal penalty."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import expm_multiply
    psi = np.sqrt(np.array([x/sum(counts) for x in counts], dtype=complex))
    dt = duration/steps
    generator = csr_matrix(-1j*dt*kinetic)
    extra = np.array([len(p)-1 for p in states])
    for j in range(steps):
        half = np.exp(-.5j*dt*final*((j+.5)/steps)**power*extra)
        psi = half*expm_multiply(generator, half*psi)
    return psi


def experiment(out):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("n orbits penalty connected components gap plateau1 plateau4 connected_survival_min quench_max gap_upper_full".split())
    for n in (6, 12, 18, 24, 30, 36):
        states, counts, kinetic = sector(n)
        sizes = np.array(list(map(len, states)))
        connected = states.index((n,))
        widths = np.array([cycle_probe(p) for p in states])
        initial = np.sqrt(np.array([x/sum(counts) for x in counts]))
        for penalty in (0., .1, .5, 1., 2., 5.):
            energy, u = np.linalg.eigh(hamiltonian(states, kinetic, penalty))
            prob = u[:,0]**2
            # Survival of the connected orbit and quench from the uniform state.
            phase = np.exp(-1j*np.outer(np.linspace(0,20,401), energy))
            row = u[connected]
            survival = abs(phase @ (row**2))**2
            quench = abs(phase @ (row*(u.T@initial)))**2
            obs = [prob[connected], prob@sizes, energy[1]-energy[0],
                   *(prob @ (widths >= 2)), survival.min(), quench.max(), 2/(n*(1-2/(n-1)))]
            writer.writerow([n,len(states),penalty]+[round(float(x),10) for x in obs])


def ramp_experiment(out):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("n power duration steps connected ground_overlap norm_error".split())
    for n in (12,24,36):
        states, counts, kinetic = sector(n)
        _, u = np.linalg.eigh(hamiltonian(states,kinetic,5.))
        for duration in (2, 10, 20):
            for power, steps in ((a,b) for a in (1,2) for b in (10*duration,20*duration)):
                psi = ramp(states,counts,kinetic,duration,steps,power=power)
                writer.writerow([n,power,duration,steps,round(float(abs(psi[states.index((n,))])**2),10),
                                 round(float(abs(u[:,0]@psi)**2),10),
                                 float(abs(np.linalg.norm(psi)-1))])


if __name__ == '__main__':
    (ramp_experiment if "--ramp" in sys.argv else experiment)(sys.stdout)
