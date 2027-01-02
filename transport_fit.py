"""Paired odd response to velocity reversal. All masses in lattice units."""
import csv
import numpy as np


def traces():
    result = {}
    for name in ('transport','native'):
        with open('docs/branch_'+name+'.csv') as f:
            for r in csv.DictReader(f):
                key = int(r['n']),r['kind'],float(r['speed']),float(r['dt'])
                result.setdefault(key,[]).append({k:float(v) for k,v in r.items() if k!='kind'})
    return result


def pairs(data):
    for (n,kind,s,dt),a in data.items():
        if s<=0:
            continue
        b = data[n,kind,-s,dt]
        t = np.array([x['t'] for x in a])
        for lo,hi in [(0,12),(12,24),(0,24)]:
            mask = (t>=lo)&(t<=hi)
            def speed(field):
                x = np.array([(u[field]-v[field])/2 for u,v in zip(a,b,strict=True)])
                slope,intercept = np.polyfit(t[mask],x[mask],1)
                residual = np.sqrt(np.mean((x[mask]-intercept-slope*t[mask])**2))
                return slope,residual
            v,err = speed('dx')
            w,_ = speed('shift')
            kinetic = a[0]['kinetic0']
            yield n,kind,s,dt,lo,hi,kinetic,v,w,err,2*kinetic/s**2,2*kinetic/v**2


if __name__=='__main__':
    with open('docs/transport_fit.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n kind speed dt start end kinetic velocity peak_velocity rms rigid_mass apparent_mass'.split())
        out.writerows(pairs(traces()))
