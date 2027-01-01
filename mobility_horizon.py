"""Longer observation on a larger torus at q=pi/6."""
import csv
import sys
from mobility import gaussian, trial

if __name__ == '__main__':
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('duration n g j dt A B delta_E current dx shift overlap peak_ratio site_ratio energy_error norm_error'.split())
    for duration in (24,48,72):
        for dt in (.2,.1):
            out.writerow((duration,*trial(gaussian(36),7,3,dt,duration)))
