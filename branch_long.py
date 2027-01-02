"""Longer kicks on the two lower branches, matched by energy fraction."""
import csv
from multiprocessing import Pool
from branch_motion import trace,prepare,HEADER

JOBS = [(p,dt) for p in (1.,.9) for dt in (.0625,.03125)]


def run(job):
    p,dt = job
    z = prepare(32,p,1)
    return [(p,*r) for r in trace(z,dt,.05,8,96,p)]


def save(results):
    with open('docs/branch_long.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['p',*HEADER.split()])
        for rows in results:
            out.writerows(rows)
            f.flush()


if __name__=='__main__':
    with Pool(4) as pool:
        save(pool.imap(run,JOBS))
