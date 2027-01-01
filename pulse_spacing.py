"""Refine only the originally unresolved timestamps, holding box length fixed."""
import csv
from multiprocessing import Pool
import numpy as np
from adaptive_pair import clusters,detect
from pulse_recheck import selected
from pair_pulse import pulse
from skyrme_motion import motion


def cases():
    with open('docs/pulse_recheck.csv') as f:
        for (i,key,dt,_),row in zip(selected(),csv.DictReader(f),strict=True):
            assert i==int(row['id'])
            times = [j/2 for j,c in enumerate(row['timeline']) if c=='B']
            if times:
                yield i,key,dt,times


def simulate(case,n,dt):
    i,key,_,times = case
    h = 24/n
    z,v = pulse(n,*key,h=h)
    drift = flux = 0.
    low = 1.
    rows = []
    for t,u,w,(a,b,l,m) in motion(z,v,dt,times[-1],h=h):
        drift = max(drift,abs((a+b+2*h**3*np.sum(abs(w)**2))/key[0]-1))
        low,flux = min(l,low),max(m,flux)
        if drift>.01:
            return None
        if t in times:
            p = abs(u[1])**2
            state,groups = detect(u)
            raw = len(clusters(p>=.5,0))
            fixed = len(clusters(p>=.5,round(1/h)))
            rows.append((i,t,n,dt,state,raw,groups,fixed,p.max(),drift,low,flux))
    return rows


def task(args):
    case,n,dt = args
    for _ in range(6):
        result = simulate(case,n,dt)
        if result is not None:
            return result
        dt /= 2
    raise RuntimeError(args)


HEADER = 'id t n dt state raw groups fixed peak drift min_overlap max_flux'.split()


def save(name,rows):
    with open('docs/spacing_'+name+'.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(HEADER)
        out.writerows(sorted(rows,key=lambda r:(int(r[0]),float(r[1]))))


def controls(rows):
    # Halve the accepted step on all trajectories where a label changed
    # or the undilated core split, retaining the entire selected time series.
    ids = {int(r[0]):float(r[3]) for r in rows if r[4]!='B' or int(r[5])>1}
    return [(c,48,ids[c[0]]/2) for c in cases() if c[0] in ids]


def batch(pool,jobs):
    jobs = sorted(jobs,key=lambda job:-job[0][3][-1]/job[2])
    return [r for result in pool.imap_unordered(task,jobs) for r in result]


if __name__=='__main__':
    with Pool(6) as pool:
        for name,n in [('original',24),('24',24),('36',36),('48',48)]:
            rows = batch(pool,[(c,n,c[2] if name=='original' else 1/32) for c in cases()])
            save(name,rows)
        save('time',batch(pool,controls(rows)))
