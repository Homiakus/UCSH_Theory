"""Energy and size scans, with controls for discretization and box size."""
import csv
import numpy as np
from skyrme import initial, relax, functional, report, unit
from acoustic import save


def radius(z,h):
    # Participation volume of the gauge-invariant bond energy density.
    e = sum(1-abs((z.conj()*np.roll(z,1,i)).sum(0))**2 for i in (1,2,3))
    if abs(e).max()<1e-12:
        return None
    return h*(3*e.sum()**2/(4*np.pi*(e*e).sum()))**(1/3)


def scan():
    for q in (1,2):
        for r in range(6,21):
            z = initial(40,r,q)
            a,b,l,f = functional(z,grad=False)
            yield q,r,a,b,a+b,l,f


def minimize_case(n,h,q,r,log,kappa,noise):
    z = initial(n,r/h,q)
    if noise:
        rng = np.random.default_rng(42)
        z = unit(z+noise*(rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)))
    it = 0
    for _ in range(4):
        z,steps = relax(z,kappa,h,300,log)
        it += steps
        stats = report(z,kappa,h,log)
        if stats[5]<1e-4:
            break
    return (n,h,q,r,int(log),kappa,noise,it,radius(z,h),*stats)


if __name__ == '__main__':
    save('skyrme_scale','q r E2 E4 E min_overlap max_flux',scan())
    with open('docs/skyrme_static.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n h q r log kappa noise iterations radius E2 E4 E min_overlap max_flux gradient degree0 degree1 helicity'.split())
        for n in (24,32,40):
            for q in (1,2):
                out.writerow(minimize_case(n,24/n,q,11,True,4,0))
                f.flush()
        for case in [(24,1,1,7,True,4,0),(24,1,1,11,True,4,.02),
                     (24,1,1,11,True,0,0),(32,1,1,11,True,4,0),
                     (32,.75,1,11,False,4,0),(32,.75,2,11,False,4,0)]:
            out.writerow(minimize_case(*case))
            f.flush()
