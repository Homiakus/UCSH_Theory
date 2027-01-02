"""Compare continuum dilation predictions to fixed-box CP1 relaxations."""
import csv
from multiprocessing import Pool
import numpy as np
from skyrme_static import minimize_case


def solve(args):
    n,q,k = args
    return minimize_case(n,24/n,q,11,True,k,0)


def scaled(rows):
    refs = {(r[0],r[2]):r for r in rows if r[5]==4}
    for r in rows:
        ref = refs[r[0],r[2]]
        scale = np.sqrt(r[5]/ref[5])
        radius,energy = scale*ref[8],scale*ref[11]
        yield (*r,radius,energy,r[8]/radius-1,r[11]/energy-1)


if __name__ == '__main__':
    jobs = [(n,q,k) for n in (40,32) for q in (2,1) for k in (2.25,4.,6.25)]
    with Pool(6) as pool:
        rows = pool.map(solve,jobs,1)
    with open('docs/energy_scaling.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(('n h q r log kappa noise iterations radius E2 E4 E min_overlap '
                      'max_flux gradient degree0 degree1 helicity predicted_radius '
                      'predicted_energy radius_residual energy_residual').split())
        out.writerows(scaled(sorted(rows)))
