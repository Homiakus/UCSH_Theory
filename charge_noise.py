"""Random smooth spinor fields, with no winding specified."""
from scipy.ndimage import gaussian_filter
import numpy as np
from charge_scan import unit,relax,stats,save


def random_field(n,seed,width,bias):
    rng = np.random.default_rng(seed)
    shape = (2,n,n,n)
    z = gaussian_filter(rng.normal(size=shape)+1j*rng.normal(size=shape),
                        (0,width,width,width),mode='wrap')
    z /= np.sqrt((abs(z)**2).mean())
    z[0] += bias
    return unit(z)


def runs():
    for bias in (2,0):
        for seed in range(6):
            z = random_field(24,seed,3,bias)
            yield (24,1,bias,seed,0,*stats(z,1))
            z,i = relax(z,steps=250)
            yield (24,1,bias,seed,i,*stats(z,1))


if __name__ == '__main__':
    import csv
    with open('docs/charge_noise.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n h bias seed iterations E2 E4 E min_overlap max_flux gradient degree0 degree1 helicity gauge_error M1 M2 M3 mean_M'.split())
        for row in runs():
            out.writerow(row)
            f.flush()
