"""Recheck separated components using physical cap radii 1 and 2."""
import csv
from adaptive_pair import detect
from pulse_spacing import cases, motion, pulse


def verify(rows):
    by_id = {i:key for i,key,_,_ in cases()}
    for r in rows:
        if int(r['fixed'])<=1:
            continue
        i,t,dt = int(r['id']),float(r['t']),float(r['dt'])
        z,v = pulse(48,*by_id[i],h=.5)
        for _,u,_,_ in motion(z,v,dt,t,h=.5):
            pass
        result,count = detect(u,collar=2)
        yield i,t,dt,count,result


if __name__=='__main__':
    with open('docs/spacing_collar.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['id','t','dt','groups','state'])
        for name in ('48','time'):
            with open('docs/spacing_'+name+'.csv') as source:
                out.writerows(verify(csv.DictReader(source)))
