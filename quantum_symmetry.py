"""Permutation-invariant edge qubits; small exact states and degree-two counting."""
import csv
import math
import sys
import numpy as np
from adaptive_geometry import dimensions, span


def basis(n, target):
    """Computational basis rows, edge occupations and diagonal energy, J=1."""
    if not 3 <= n <= 6 or not 0 <= target < n:
        raise ValueError("use 3 to 6 vertices and a feasible target range")
    i, j = np.triu_indices(n, 1)
    bits = ((np.arange(1 << len(i))[:, None] >> np.arange(len(i))) & 1).astype(float)
    incidence = np.eye(n)[i]+np.eye(n)[j]
    energy = ((bits @ incidence-target)**2).sum(1)
    return bits, energy


def state(bits, energy, pulse=0., time=0., cooling=0.):
    """One initial Ry pulse on edge 0, followed by diagonal evolution/filter."""
    if cooling < 0:
        raise ValueError("negative filter time")
    angle = np.pi/4+pulse/2
    amp = np.where(bits[:, 0] == 1, np.sin(angle), np.cos(angle))
    psi = amp*np.exp(-(cooling+1j*time)*(energy-energy.min()))
    norm = np.linalg.norm(psi)
    return psi/norm


def mix(psi, energy, duration=.37, angle=.23):
    """One unitary layer: degree phase, then the same X rotation on every edge."""
    out = psi*np.exp(-1j*duration*energy)
    c, s = np.cos(angle), -1j*np.sin(angle)
    for k in range(len(psi).bit_length()-1):
        block = out.reshape(-1, 2, 1 << k)
        block[:] = c*block + s*block[:, ::-1, :]
    return out


def cycle_counts(n):
    """Number of labelled simple two-regular graphs for every size <= n."""
    counts = [1]+[0]*n
    for m in range(3, n+1):
        choices = 1
        for k in range(3, m+1):
            choices *= (m-2 if k == 3 else m-k+1)
            counts[m] += ((m-1)*choices//2)*counts[m-k]
    return counts


def component_sizes(n, counts, rng):
    """Sample component sizes in order of least remaining label."""
    if n < 3:
        raise ValueError("no two-regular graph")
    parts = []
    while n:
        weights = [math.perm(n-1, k-1)//2*counts[n-k] for k in range(3,n+1)]
        pick = rng.randrange(counts[n])
        for k, weight in enumerate(weights, 3):
            if pick < weight:
                parts.append(k)
                n -= k
                break
            pick -= weight
    return parts


def cycle_probe(parts):
    levels = np.concatenate([1-np.cos(2*np.pi*np.arange(k)/k) for k in parts])
    d = dimensions(levels)
    return span(4+abs(d-1), .1), span(d)


def experiment(out, samples, dynamics):
    import random
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("n target pulse time cooling ground_weight edge0 edge_spread energy".split())
    for n in (4, 6):
        for target in (1, 2, 3):
            bits, energy = basis(n, target)
            for pulse in (0., .001, .1):
                for time, cooling in [(0,0), (.7,0), (7,0), (0,.5), (0,3)]:
                    p = abs(state(bits,energy,pulse,time,cooling))**2
                    marginal = p @ bits
                    vals = [p[energy == 0].sum(), marginal[0], np.ptp(marginal), p@energy]
                    writer.writerow([n,target,pulse,time,cooling]+[round(float(x),12) for x in vals])
    writer = csv.writer(dynamics, lineterminator="\n")
    writer.writerow("n target pulse layer mean_edge spread ground_weight".split())
    for n in (4, 6):
        for target in (1, 2, 3):
            bits, energy = basis(n, target)
            for pulse in (0., .001, .1):
                psi = state(bits, energy, pulse)
                for layer in range(17):
                    p = abs(psi)**2
                    marginal = p @ bits
                    vals = [marginal.mean(), np.ptp(marginal), p[energy == 0].sum()]
                    writer.writerow([n,target,pulse,layer]+[round(float(x),12) for x in vals])
                    psi = mix(psi, energy)
    writer = csv.writer(samples, lineterminator="\n")
    writer.writerow("n seed exact_connected components largest width1 width4".split())
    counts = cycle_counts(512)
    for n in (32, 128, 512):
        prob = (math.factorial(n-1)//2)/counts[n]
        for seed in range(100):
            parts = component_sizes(n, counts, random.Random(n*1000+seed))
            writer.writerow([n,seed,round(prob,10),len(parts),max(parts),*cycle_probe(parts)])


if __name__ == '__main__':
    with open(sys.argv[1], 'w', newline='') as samples, open(sys.argv[2], 'w', newline='') as dynamics:
        experiment(sys.stdout, samples, dynamics)
