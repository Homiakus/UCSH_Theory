"""Smooth periodic lift from the gauge-invariant plaquette flux."""
import numpy as np


def smooth(z):
    n = z.shape[1]
    links = [(z.conj()*np.roll(z,-1,i+1)).sum(0) for i in range(3)]
    d = [v for v in np.meshgrid(*([np.exp(2j*np.pi*np.fft.fftfreq(n))-1]*3),
                                  sparse=True,indexing='ij')]
    denom = sum(abs(v)**2 for v in d)
    denom[0,0,0] = np.inf
    a = [np.zeros_like(links[0]) for _ in range(3)]
    for i,j in [(0,1),(1,2),(2,0)]:
        u,v = links[i],links[j]
        f = np.angle(u*np.roll(v,-1,i)*(v*np.roll(u,-1,j)).conj())
        fk = np.fft.fftn(f)/denom
        a[j] += d[i].conj()*fk
        a[i] -= d[j].conj()*fk
    # Match the three Wilson loops, then integrate the flat difference.
    delta = []
    for i in range(3):
        diff = np.fft.ifftn(a[i]).real-np.angle(links[i])
        period = np.moveaxis(diff,i,0)[:,0,0].sum()
        delta.append(diff-np.angle(np.exp(1j*period))/n)
    phase = np.zeros_like(delta[0])
    for i in range(3):
        inc = np.roll(np.cumsum(delta[i],axis=i),1,i)
        inc[tuple(slice(None) if j!=i else 0 for j in range(3))] = 0
        phase += inc[tuple(slice(None) if j<=i else slice(0,1) for j in range(3))]
    err = max(abs(np.exp(1j*(np.roll(phase,-1,i)-phase-delta[i]))-1).max()
              for i in range(3))
    return z*np.exp(1j*phase),err
