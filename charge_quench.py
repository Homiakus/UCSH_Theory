"""Conservative evolution from constant spin plus a random horizontal velocity."""
import csv
import numpy as np
from scipy.ndimage import gaussian_filter
from skyrme_motion import motion
from skyrme_gauge import smooth
from hopf import degree, helicity


def experiment(seed,energy,dt,n=24,duration=48):
    rng = np.random.default_rng(seed)
    z = np.zeros((2,n,n,n),complex)
    z[0] = 1
    v = np.zeros_like(z)
    v[1] = gaussian_filter(rng.normal(size=z[0].shape)+1j*rng.normal(size=z[0].shape),
                           2,mode='wrap')
    v *= np.sqrt(energy/(2*(abs(v)**2).sum()))
    drift = high = 0.
    low = 1.
    for t,u,w,(a,b,l,f) in motion(z,v,dt,duration):
        drift = max(drift,abs((a+b+2*(abs(w)**2).sum())/energy-1))
        low,high = min(low,l),max(high,f)
        if t%6==0:
            s,err = smooth(u)
            valid = err<1e-8
            yield (seed,energy,dt,t,a,b,drift,low,high,err,
                   degree(s) if valid else '',degree(s,1) if valid else '',helicity(u))


if __name__ == '__main__':
    with open('docs/charge_quench.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed energy dt t E2 E4 drift min_overlap max_flux gauge_error degree0 degree1 helicity'.split())
        for e in (750,1500):
            for seed in range(3):
                out.writerows(experiment(seed,e,.125))
                f.flush()
