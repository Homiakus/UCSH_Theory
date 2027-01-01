"""Energy relaxation from two disjoint unit textures, not a scattering simulation."""
import csv
import numpy as np
from skyrme import initial, relax, report


def pair(angle):
    u = initial(32,7,1)
    left,right = [np.roll(u,s,axis=1) for s in (-7,7)]
    right[1] *= np.exp(1j*angle)
    left[:,16:] = right[:,16:]
    return left


if __name__ == '__main__':
    with open('docs/skyrme_pair.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('angle iterations E2 E4 E min_overlap max_flux gradient degree0 degree1 helicity'.split())
        for angle in (0,np.pi):
            z = pair(angle)
            out.writerow((angle,0,*report(z)))
            i = 0
            for _ in range(3):
                z,steps = relax(z,steps=250)
                i += steps
                stats = report(z)
                out.writerow((angle,i,*stats))
                f.flush()
                if stats[5]<1e-4:
                    break
