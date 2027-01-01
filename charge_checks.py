"""Refinement, broken initial symmetry and longer relaxation for selected charges."""
from charge_scan import axial, unit, relax, stats, save
import numpy as np


def checks():
    for n,q,noise,blocks in [(32,7,0,9),(32,8,0,9),(32,4,.015,7),
                             (40,1,0,4),(40,4,0,4),(40,8,0,6)]:
        h = 32/n
        z = axial(n,q)
        if noise:
            rng = np.random.default_rng(42)
            z = unit(z+noise*(rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)))
        i = 0
        for _ in range(blocks):
            z,steps = relax(z,h=h,steps=200)
            i += steps
            row = stats(z,h)
            yield n,h,q,i,*row
            if row[5]<1e-4:
                break


if __name__ == '__main__':
    save('charge_checks',checks())
