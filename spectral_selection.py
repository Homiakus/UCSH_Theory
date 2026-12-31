"""Dimension-free spectral action on top of reversible joint-geometry sweeps."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from adaptive_geometry import lap, SCALES, dimensions, span
from joint_geometry import chain, start, cost, common_window


def spectrum(b):
    deg = b.sum(1).mean()
    if deg <= 0:
        raise ValueError("need a positive mean degree")
    ev = np.linalg.eigvalsh(lap(b.astype(float))/deg)
    ev[np.abs(ev) < 1e-10] = 0.
    return ev


def action(ev, scales):
    """Mean squared logarithmic slope of spectral dimension on a fixed grid."""
    ev = np.asarray(ev)
    scales = np.asarray(scales)
    if (ev.ndim != 1 or scales.ndim != 1 or not scales.size
            or not np.isfinite(ev).all() or not np.isfinite(scales).all()
            or np.any(ev < 0) or not np.any(ev > 0) or np.any(scales <= 0)):
        raise ValueError("invalid spectrum or scales")
    u = np.outer(scales, ev)
    heat = np.exp(-u)
    mean = (u*heat).sum(1)/heat.sum(1)
    # Tilt by eigenvalue and shift to avoid 0/0 at large scales.
    pos = u[:, ev > 0]
    tilted = pos*np.exp(pos.min(1,keepdims=True)-pos)
    slope = 1+mean-(pos*tilted).sum(1)/tilted.sum(1)
    return float(slope@slope/len(slope))


def trial(params):
    n, seed, lower, strength, duration = params
    b = start(n,seed)
    _,b,_ = next(chain(b,6,9,seed+100,(30,)))
    scales = lower*2.**(np.arange(25)/8)
    ev = spectrum(b)
    score = action(ev, scales)
    accepted = 0
    history = []
    rng = np.random.default_rng([n,seed,2026])
    for step in range(duration+1):
        if step:
            _,candidate,_ = next(chain(b,6,9,int(rng.integers(2**32)),(1,)))
            levels = spectrum(candidate)
            new = action(levels, scales)
            if np.log(max(rng.random(),1e-300)) < -strength*n*(new-score):
                b,ev,score = candidate,levels,new
                accepted += 1
        if step in (0,duration//2,duration):
            d = dimensions(ev)
            window = d[(SCALES >= lower) & (SCALES <= 8*lower)]
            vals = [cost(b)/(b.sum()/2),score,window.min(),window.mean(),
                    window.max(),span(d)]
            history.append(([*params[:4],step,accepted,int((ev==0).sum())]+
                            [round(float(x),10) for x in vals], d))
    return history


def experiment(out, workers=1, extended=False):
    writer = csv.writer(out,lineterminator="\n")
    writer.writerow("n seed lower strength step accepted components cost action min_d mean_d max_d width4 common_width common_center".split())
    sizes = (64,128,256) if extended else (32,64,128)
    strengths = (0,10) if extended else (0,1,10)
    seeds = range(5,8) if extended else range(5)
    params = [(n,s,l,g,500 if extended else 100) for l in (1,4)
              for g in strengths for s in seeds for n in sizes]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = iter(pool.map(trial,params))
        for _ in range(len(params)//3):
            group = [next(results) for _ in range(3)]
            for snapshot in zip(*group):
                width,center = common_window([x[1] for x in snapshot])
                for row,_ in snapshot:
                    writer.writerow(row+[width,round(float(center),10)])


if __name__ == '__main__':
    experiment(sys.stdout, int(sys.argv[1]) if len(sys.argv)>1 else 1, "--extended" in sys.argv)
