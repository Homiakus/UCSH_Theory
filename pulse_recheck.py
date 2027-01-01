import csv
from multiprocessing import Pool
from adaptive_pair import detect
from hopf_pair import motion
from pair_pulse import pulse


def selected():
    best = {}
    with open('docs/pulse_results.csv') as f:
        for r in csv.DictReader(f):
            key = tuple(float(r[k]) for k in 'energy radius width k tilt node'.split())
            if '!' not in r['timeline']:
                best[key] = min(best.get(key,(1.,'')),(float(r['dt']),r['timeline']))
    return [(i,key,*best[key]) for i,key in enumerate(sorted(best),1)]


def replay(args):
    i,key,dt,timeline = args
    seq = list(timeline)
    for t,u,v,_ in motion(*pulse(24,*key),dt,12):
        if t%.5 or timeline[int(2*t)]!='B':
            continue
        p = abs(u[1])**2
        assert p[[0,1,-1,-2,10,11,12,13]].max()>=.5
        seq[int(2*t)] = detect(u)[0]
    return i,dt,''.join(seq)


if __name__=='__main__':
    with Pool(6) as pool,open('docs/pulse_recheck.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['id','dt','timeline'])
        out.writerows(pool.imap(replay,selected()))
