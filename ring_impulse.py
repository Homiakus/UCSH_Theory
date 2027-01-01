"""Oriented area impulse and integrated current of prepared loops."""
import numpy as np
from rings import phase, disk, relax, RHO
from acoustic import save


def impulse(u):
    dx = np.angle(u.conj()*np.roll(u,-1,0))
    area = -np.rint(dx.sum(axis=0)/(2*np.pi)).sum()
    current = -(u.conj()*np.roll(u,-1,0)).imag.sum()/3
    return area,2*np.pi*RHO*area,current


if __name__ == '__main__':
    save('ring_impulse','n r sign area impulse current',
         ((40,r,s,*impulse(relax(phase(40,disk(40,r,0,s)))))
          for r in (4,6,8,10) for s in (1,-1)))
