"""Resolve a change of discrete degree using two cube diagonals and smaller time steps."""
from acoustic import save
from hopf import degree, texture, evolve_pair, RHO, density, helicity


def check(dt):
    for t,u in evolve_pair(texture(32,15,1),dt,76):
        if 62<=t<=74 and t%1==0:
            # Reflection reverses orientation and chooses another tetrahedralization.
            yield dt,t,degree(u),-degree(u[:,::-1]),density(u).min()/RHO,helicity(u)


if __name__ == '__main__':
    save('hopf_resolution','dt t degree reflected min_density helicity',
         (row for dt in (.5,.25,.125) for row in check(dt)))
