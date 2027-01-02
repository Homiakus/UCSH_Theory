"""All energies and speeds in model units. No free speed parameter."""
import numpy as np
from dispersion import wave
from momentum_fit import traces


def data(n):
    if n==32:
        return {s:r for (s,dt),r in traces().items() if dt==1/16}
    rows = np.genfromtxt(f'docs/dispersion{n}.csv',names=True,delimiter=',')
    return {s:rows[rows['s']==s] for s in np.unique(rows['s'])}


def compare(a,b):
    def odd(field):
        return (a[field]-b[field])/2
    v = np.polyfit(a['t'],odd('dx'),1)[0]
    k = (a['kinetic'][0]+b['kinetic'][0])/2
    e0 = a['potential'][0]
    p4,p = (odd(key)[1:].mean() for key in ('p4','p6'))
    # If E^2 = E0^2 + c^2 P^2, this equals c^2.
    ratio = k*(2*e0+k)/p**2
    return v,e0,p,p/v,2*k/v**2,ratio,np.sqrt(e0*v/p),p4/p


if __name__=='__main__':
    print('n s v E0 P6 MP ME c2_shell c_rest P4/P6')
    for n in (24,32,40):
        rows = data(n)
        print('wave phase speed',wave(n)*16/(2*np.pi))
        for s in sorted(x for x in rows if x>0):
            print(n,s,*(round(x,6) for x in compare(rows[s],rows[-s])))
