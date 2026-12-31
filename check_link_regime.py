"""Fresh starts for the selected regime; update disjoint pairs in parallel."""
import csv
import sys
import numpy as np
from scipy.special import expit
from local_links import observables, control


def rounds(order):
    """Round robin, each unordered pair occurs exactly once."""
    if len(order)%2:
        raise ValueError("use an even number of vertices")
    a = order.copy()
    for _ in range(len(a)-1):
        yield a[:len(a)//2].copy(), a[len(a)//2:][::-1].copy()
        a[1:] = np.roll(a[1:], 1)


def experiment(out, n=128, runs=64):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("chain start scan mode edges degree_var isolated components largest_fraction gap width4".split())
    rng = np.random.default_rng(20261231)
    b = np.zeros((runs,n,n),bool)
    b[1::2] = ~np.eye(n,dtype=bool)
    deg = b.sum(2)
    for scan in range(1,41):
        for i,k in rounds(rng.permutation(n)):
            old = b[:,i,k].astype(int)
            p = expit(4.-(deg[:,i]+deg[:,k]-2*old))
            new = (rng.random(p.shape)<p).astype(int)
            b[:,i,k] = b[:,k,i] = new
            deg[:,i] += new-old
            deg[:,k] += new-old
        if scan in (10,20,40):
            assert np.array_equal(deg,b.sum(2))
            for idx,graph in enumerate(b):
                other = control(n,graph.sum()//2,np.random.default_rng([999,idx,scan]))
                for mode,x in [('local',graph),('uniform',other)]:
                    writer.writerow([idx,idx%2,scan,mode]+
                                    [round(float(v),9) for v in observables(x)])


if __name__ == '__main__':
    experiment(sys.stdout)
