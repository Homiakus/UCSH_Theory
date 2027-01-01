"""Coaxial rings, opposite orientations and a same-orientation control."""
import csv
from rings import disk,phase,relax,run

if __name__ == '__main__':
    with open('docs/ring_collision.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n r sign_right dt t count ambiguous nodes x radius nodes2 x2 radius2 current excess drift norm_error min_ratio'.split())
        for n,r,sign in [(40,6,-1),(40,6,1),(40,8,-1),(48,6,-1)]:
            u = relax(phase(n,disk(n,r,-7,1)+disk(n,r,7,sign)))
            for dt in (.5,.25):
                for row in run(u,dt,144,6):
                    out.writerow((n,r,sign,dt,*row))
                f.flush()
