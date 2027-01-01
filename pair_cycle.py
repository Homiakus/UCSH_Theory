"""Finite-volume CP1 pair experiment with reversal and independent controls."""
import csv
import numpy as np
from hopf_pair import pair,approach,charge,local,energy,core,motion


def diagnose(u):
    q,err = charge(u)
    checks = [local(u,i) for i in (-1,0,1)]
    ok = checks[1][0] is not None and checks[1][1] is not None and all(
        a[:2]==checks[1][:2] for a in checks)
    return (q,err,*checks[1],int(ok),max(x[2] for x in checks),core(u),abs(u[1]).max()**2)


def trace(z,v,dt,duration,interval):
    e0 = energy(z,v)
    drift = high = 0.
    low = 1.
    for t,u,w,(a,b,l,f) in motion(z,v,dt,duration):
        k = 2*(abs(w)**2).sum()
        drift = max(drift,abs((a+b+k)/e0-1))
        low,high = min(low,l),max(high,f)
        if t%interval==0:
            yield u,w,(t,a,b,k,a+b+k,drift,low,high,*diagnose(u))


def finish(z,v,dt,T):
    for _,u,w,_ in motion(z,v,dt,T):
        pass
    return u,w


def flat_control(z,v):
    # Choose the local representative with real positive first component.
    # Rotate its horizontal tangent to the north pole without changing its norm.
    a,b = z
    out = np.zeros_like(z)
    out[0] = 1
    w = np.zeros_like(v)
    w[1] = (a*v[1]-b*v[0])*np.exp(-2j*np.angle(a))
    return out,w


HEADER = 't E2 E4 kinetic total max_drift min_overlap max_flux global gauge_error left right edge robust max_edge half_distance peak'


def forward():
    with open('docs/pair_cycle.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(('n angle speed dt direction '+HEADER+' field_error velocity_error').split())
        for n,angle,speed,dt in [(32,0,.45,.125),(32,0,.45,.0625),
                                 (32,np.pi,.45,.125),(32,0,0,.125),
                                 (32,np.pi,0,.125),(40,0,.45,.125)]:
            z = pair(n=n,angle=angle)
            v = approach(z,speed)
            for u,w,row in trace(z,v,dt,16,4):
                out.writerow((n,angle,speed,dt,1,*row,'',''))
                f.flush()
            if angle==0 and speed:
                for a,b,row in trace(u,-w,dt,16,4):
                    errors = (abs(a-z).max(),abs(b+v).max()) if row[0]==16 else ('','')
                    out.writerow((n,angle,speed,dt,-1,*row,*errors))
                    f.flush()


if __name__ == '__main__':
    forward()
