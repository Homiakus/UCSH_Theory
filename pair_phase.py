"""Rotate horizontal velocity at fixed field and fixed kinetic density."""
import csv
import numpy as np
from hopf_pair import pair, approach, energy
from pair_cycle import finish, trace, HEADER


def runs(dt):
    z = pair()
    u,w = finish(z,approach(z,.45),dt,16)
    for angle in (0.,.125,.25,.5,1.):
        v = -w*np.exp(1j*np.pi*angle)
        for _,_,row in trace(u,v,dt,16,16):
            if row[0]:
                yield dt,angle,energy(u,v),*row


if __name__ == '__main__':
    with open('docs/pair_phase.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(('dt angle_pi initial_energy '+HEADER).split())
        for dt in (.125,.0625):
            for row in runs(dt):
                out.writerow(row)
                f.flush()
