"""Fit on r=12..18, compare on r=19..24. Relative RMS via log ratios."""
import csv
import sys
import numpy as np


def compare(rows):
    for (length,width) in [(96,24),(64,16)]:
        for phi in [0,np.pi]:
            sel = rows[(rows[:,0]==length)&(rows[:,2]==phi)]
            r = sel[:,3]
            train = (r>=12)&(r<=18)
            test = (r>=19)&(r<=24)
            y = np.log(abs(sel[:,4])*r)
            slope,b = np.polyfit(r[train],y[train],1)
            f = abs(sel[:,5])
            # Compare forces from centered differences of both potentials.
            pred = lambda x: np.exp(b+slope*x)/x
            short = (pred(r-1)-pred(r+1))/2
            inverse = np.exp(y[train].mean())/(r*r-1)
            rms = lambda model: np.sqrt(np.mean(np.log(model[test]/f[test])**2))
            yield length,width,phi,-slope,rms(short),rms(inverse)


if __name__ == '__main__':
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('length width phase decay exp_log_rmse coulomb_log_rmse'.split())
    out.writerows(compare(np.loadtxt('docs/pair_force.csv',delimiter=',',skiprows=1)))
