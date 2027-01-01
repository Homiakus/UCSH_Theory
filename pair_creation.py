"""Reverse-velocity scan and uniform-field controls at matched total energy."""
import csv
import numpy as np
from pair_cycle import pair,approach,finish,energy,trace,flat_control,HEADER


def runs(dt):
    z = pair()
    u,w = finish(z,approach(z,.45),dt,16)
    flat,tangent = flat_control(u,-w)
    for factor in (0.,.5,.75,.875,.9375,1.,1.125,1.25):
        e = energy(u,-factor*w)
        for label,a,b in [('reverse',u,-factor*w),
                          ('flat',flat,tangent*np.sqrt(e/energy(flat,tangent)))]:
            for _,_,row in trace(a,b,dt,16,16):
                if row[0]:
                    yield dt,label,factor,e,*row


if __name__ == '__main__':
    with open('docs/pair_creation.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(('dt start factor initial_energy '+HEADER).split())
        for dt in (.125,.0625):
            for row in runs(dt):
                out.writerow(row)
                f.flush()
