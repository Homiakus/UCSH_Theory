"""Off-axis packets with unequal amplitudes, inward or outward initial tangent."""
import csv
from itertools import product
from multiprocessing import Pool
import numpy as np
from skyrme import project
from hopf_pair import energy, motion
from adaptive_pair import detect


def packets(n,shift,phase,boost):
    x,y,z = np.ogrid[tuple(slice(.5-n/2,n/2) for _ in range(3))]
    b = v = 0.
    for sign,amp in [(1,.66),(-1,.52)]:
        dx = x+sign*5
        dy = y+sign*shift/2
        rho = np.hypot(dy,z)
        g = np.exp(-.5*((dx/2)**2+((rho-2.8)/1.6)**2))*np.tanh(rho)
        part = amp*g*np.exp(1j*(np.arctan2(z,dy)+sign*.65*dx+(phase if sign<0 else 0)))
        b = b+part
        v = v-sign*boost*part*(-dx/4+1j*sign*.65)
    a = np.sqrt(1-abs(b)**2)
    u = np.stack((a,b))
    w = np.stack((-(b.conj()*v).real/a,v))
    return u,project(u,w)


def run(args):
    dt,shift,phase,boost = args
    z,v = packets(24,shift,phase,boost)
    e = energy(z,v)
    drift = peak = 0.
    low = 1.
    timeline = ''
    center = center_time = 0.
    for t,u,w,(a,b,l,h) in motion(z,v,dt,12):
        drift = max(drift,abs((a+b+2*np.sum(abs(w)**2))/e-1))
        low = min(low,l)
        if drift>.01:
            timeline += '!'
            break
        if t%.5==0:
            timeline += detect(u)[0]
            m = len(u[0])//2
            signal = np.sum(abs(u[1,m-1:m+1])**2)
            if signal>center:
                center,center_time = signal,t
            peak = max(peak,abs(u[1]).max()**2)
    return *args,e,drift,low,peak,center,center_time,timeline


def grid():
    return product((.125,.0625),(0.,3.),(0.,np.pi/2,np.pi),(1.,2.,-2.,4.,-4.,5.,-5.))


if __name__=='__main__':
    with Pool(6) as pool,open('docs/wave_impact.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('dt shift phase boost energy drift min_overlap peak center center_time timeline'.split())
        for row in pool.imap(run,grid()):
            out.writerow(row)
            f.flush()
