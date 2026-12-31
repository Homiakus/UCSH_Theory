"""Cross-size replication of the selected high-penalty regime."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from joint_geometry import trial, common_window


def experiment(out, workers=1):
    w = csv.writer(out, lineterminator="\n")
    w.writerow("seed connected_count width_three width_four center_four".split())
    with ProcessPoolExecutor(workers) as pool:
        for seed in range(3, 11):
            runs = list(pool.map(trial, [(n,seed,9,27,'direct') for n in (32,64,128,256)]))
            curves = [run[-1][1] for run in runs]
            connected = sum(run[-1][0][8] == 1 for run in runs)
            w.writerow([seed,connected,common_window(curves[:3])[0],*common_window(curves)])


if __name__ == '__main__':
    experiment(sys.stdout, int(sys.argv[1]) if len(sys.argv)>1 else 1)
