"""Summarize direction-paired trajectories. Equal weights for t=2,4,...,24."""
import numpy as np
from branch_momentum import JOBS


def traces():
    data = np.genfromtxt('docs/momentum.csv',delimiter=',',names=True)
    return {(s,dt):data[(data['s']==s)&(data['dt']==dt)] for s,dt in JOBS}


def summary(data):
    for (s,dt),a in sorted(data.items()):
        if s<=0:
            continue
        b = data[-s,dt]
        def odd(key):
            return (a[key]-b[key])/2
        def even(key):
            return (a[key]+b[key])/2
        v = np.polyfit(a['t'],odd('dx'),1)[0]
        k = even('kinetic')[0]
        yield (s,dt,v,2*k/v**2,
               *(odd(key)[1:].mean()/v for key in ('pstart','p2','p4','p6')),
               abs(odd('p6')/odd('p6')[0]-1).max()*100,
               *(even(key)[1:].mean()*100/k for key in ('transfer','residual','outside')),
               (even('potential')[1:]-even('potential')[0]).mean()*100/k,
               100*(2*even('transfer')[1:].mean()/(odd('p6')[1:].mean()*v)-1))


if __name__=='__main__':
    print('s dt v ME Mstart M2 M4 M6 drift6% transfer% residual% outside% potential% mismatch%')
    for row in summary(traces()):
        print(*(f'{x:.7g}' for x in row))
