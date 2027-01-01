"""Separate spatial refinement from increasing the physical size of the preparation."""
from acoustic import save
from hopf import texture,evolve_pair,density,degree,helicity,RHO
from hopf_runs import diagnose


def series(n,r,h,dt,T):
    for t,u in evolve_pair(texture(n,r,1),dt,T,h):
        if t%8:
            continue
        d0,d1,cs,low,p,_ = diagnose(u)
        yield n,r,h,dt,t,d0,d1,-degree(u[:,::-1]),cs,low,p


if __name__ == '__main__':
    save('hopf_scale','n radius_sites h dt t degree0 degree1 reflected helicity min_dot min_density',
         (row for params in [(48,22.5,2/3,.125,96),(48,23,1,.5,240)]
          for row in series(*params)))
