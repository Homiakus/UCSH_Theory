"""Annular pulses independent of prior trajectories. All lengths in lattice units."""
import csv
from itertools import product
from multiprocessing import Pool
import numpy as np
from hopf_pair import local, motion, charge
from skyrme import functional


def pulse(n,energy,radius,width,k,tilt,node,wind=1,h=1.):
    x,y,z = np.ogrid[tuple(slice(.5-n/2,n/2) for _ in range(3))]
    x,y,z = h*x,h*y,h*z
    rho = np.hypot(y,z)
    field = np.zeros((2,n,n,n),complex)
    v = np.zeros_like(field)
    phase = np.exp(1j*wind*np.arctan2(z,y))
    env = np.tanh(rho)*np.exp(-.5*((x/width)**2+((rho-radius)/1.8)**2))
    field[1] = 1j*phase*tilt*np.tanh((rho-radius)/1.2)*np.sqrt(env)
    field[0] = np.sqrt(1-abs(field[1])**2)
    amplitude = phase*np.exp(1j*k*rho)*env*(1-node*(x/width)**2)
    v[1] = amplitude*field[0]
    v[0] = -amplitude*field[1].conj()
    e = sum(functional(field,h=h,grad=False)[:2])
    if e>=energy:
        raise ValueError('energy below static cost')
    v *= np.sqrt((energy-e)/(2*h**3*np.sum(abs(v)**2)))
    return field,v


def classify(u):
    p = abs(u[1])**2
    n = len(p)
    peak = p.max()
    edge = p[[0,1,-1,-2,n//2-2,n//2-1,n//2,n//2+1]].max()
    if peak < .5:
        return 'north',peak,edge
    if edge >= .5:
        return 'blocked',peak,edge
    cuts = [local(u,i)[:2] for i in (-1,0,1)]
    if None in cuts[0] or len(set(cuts))!=1:
        return 'ambiguous',peak,edge
    if cuts[0]==(0,0):
        return 'zero',peak,edge
    if cuts[0] in [(1,-1),(-1,1)] and charge(u)[0]==0:
        return 'pair',peak,edge
    return 'other',peak,edge


HEADER = ('n dt energy radius width k tilt node t drift min_overlap max_flux '
          'state peak edge').split()


def run(args):
    n,dt,energy,*params = args
    z,v = pulse(n,energy,*params)
    rows = []
    drift = flux = 0.
    low = 1.
    for t,u,w,(a,b,l,h) in motion(z,v,dt,12):
        drift = max(drift,abs((a+b+2*np.sum(abs(w)**2))/energy-1))
        low,flux = min(low,l),max(flux,h)
        if drift>.01:
            rows.append((*args,t,drift,low,flux,'abort','',''))
            break
        if t%.5==0:
            rows.append((*args,t,drift,low,flux,*classify(u)))
    return rows


def grid():
    for energy,radius,width in product((1500,2400,3600),(2.5,3.5),(1.5,2.5)):
        for k,tilt,node in product((0.,.6),(0.,.65),(0.,.8)):
            yield 24,.125,energy,radius,width,k,tilt,node


def save(name,params):
    with open('docs/'+name+'.csv','w',newline='') as f, Pool(6) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(HEADER)
        for rows in pool.imap(run,params):
            out.writerows(rows)
            f.flush()


def summarize():
    from itertools import groupby
    with open('docs/pulse_results.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(HEADER[:8]+['stop','drift','min_overlap','max_flux','max_peak',
                                 'max_zero_peak','timeline'])
        for name in ('pulse_scan','pulse_fine','pulse_retry','pulse_last'):
            with open('docs/'+name+'.csv') as source:
                rows = csv.reader(source)
                next(rows)
                for params,group in groupby(rows,lambda r:r[:8]):
                    g = list(group)
                    peak = max(float(r[13]) for r in g if r[13])
                    zero = max((float(r[13]) for r in g if r[12]=='zero'),default='')
                    codes = dict(north='N',blocked='B',zero='Z',pair='P',
                                 ambiguous='?',other='O',abort='!')
                    out.writerow(params+g[-1][8:12]+[peak,zero,''.join(codes[r[12]] for r in g)])


def retry(name='pulse_fine',dt=.015625):
    with open('docs/'+name+'.csv') as f:
        return [(int(r[0]),dt,*map(float,r[2:8]))
                for r in csv.reader(f) if r[12]=='abort']


if __name__ == '__main__':
    save('pulse_scan',grid())
    save('pulse_fine',((n,dt/2,*p) for n,dt,*p in grid()))
    save('pulse_retry',retry())
    save('pulse_last',retry('pulse_retry',.00390625))
    summarize()
