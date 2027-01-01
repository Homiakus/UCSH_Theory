"""Periodic focusing DNLS. Unit norm, translation invariant coupling."""
import csv
import sys
import numpy as np


def frames(z, g, dt, duration):
    z = z.astype(complex)
    k = 2*np.pi*np.fft.fftfreq(len(z))
    axes = np.meshgrid(*([k]*z.ndim), indexing='ij', sparse=True)
    e = sum(1-np.cos(x) for x in axes)/z.ndim
    phase = np.exp(-1j*dt*e)
    for i in range(round(duration/dt)+1):
        p = abs(z)**2
        yield i*dt, z, p, e
        z = z * np.exp(0.5j*g*dt*p)
        z = np.fft.ifftn(phase*np.fft.fftn(z))
        z = z * np.exp(0.5j*g*dt*abs(z)**2)


def evolve(z, g, dt, duration):
    for t, z, p, e in frames(z, g, dt, duration):
        ipr = (p*p).sum()
        energy = (e*abs(np.fft.fftn(z))**2).sum()/z.size - g*ipr/2
        yield t, p.sum(), energy, ipr, p.max(), p.flat[0]


def run(n, d, seed, g, dt, duration=120):
    z = np.ones((n,)*d)
    if seed == -1:
        z.fill(0)
        z.flat[0] = 1
    elif seed >= 0:
        z += 0.001*np.random.default_rng(seed).standard_normal(z.shape)
    z /= np.linalg.norm(z)
    t, mass, energy, ipr, peak, origin = np.array(list(evolve(z,g,dt,duration))).T
    return (n,d,seed,g,dt,duration,peak[0],peak.max(),ipr[t>=duration/2].mean(),
            origin.min(),abs(mass-1).max(),abs(energy-energy[0]).max())


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow('side dim seed g dt duration initial_peak max_peak late_mean_ipr min_origin mass_error energy_error'.split())
    for n,d in [(64,1),(8,2),(4,3)]:
        for seed in [-2,-1,0,1,2]:
            for g in ([0,8,16] if d == 3 and seed >= 0 else [0,8]):
                for dt in [0.04,0.02]:
                    out.writerow(run(n,d,seed,g,dt))
