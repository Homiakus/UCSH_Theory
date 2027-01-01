"""Acoustic geometry of the staggered saturable branch."""
import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root
from collective import alpha
from saturable import response

RHO = 1/512


def speed(rho):
    return np.sqrt(alpha(rho)/6)


def frequency(rho,k):
    e = (1-np.cos(k))/3
    return np.sqrt(e*(e+alpha(rho)))


def clocks(rho):
    c = speed(rho)/speed(RHO)
    return (rho,speed(rho),c,np.sqrt(rho/RHO*c),
            *(frequency(rho,2*np.pi/n)/frequency(RHO,2*np.pi/n)
              for n in (256,16,8)))


def medium(x,contrast):
    excess = contrast*np.exp(-np.dot(x,x)/2)
    return RHO*(1+excess),-RHO*excess*x


def flow(state,contrast,lattice):
    x,k = state[:2],state[2:]
    rho,gradient = medium(x,contrast)
    a = alpha(rho)
    da = 60*(1-100*rho)/(1+100*rho)**3*gradient
    if lattice:
        e = (1-np.cos(k)).sum()/3
        h = np.sqrt(e*(e+a))
        v = (2*e+a)*np.sin(k)/(6*h)
        dk = -e*da/(2*h)
    else:
        h = speed(rho)*np.linalg.norm(k)
        v = speed(rho)*k/np.linalg.norm(k)
        dk = -h*da/(2*a)
    return h,np.r_[v,dk]


def ray(contrast,b,k,lattice,tol=1e-10):
    start = np.array([-6.,b,k,0.])
    def exit_plane(t,z):
        return z[0]-6
    exit_plane.terminal = True
    sol = solve_ivp(lambda t,z:flow(z,contrast,lattice)[1],(0,250),start,
                    events=exit_plane,rtol=tol,atol=tol*1e-2,max_step=1.)
    if sol.status != 1:
        raise RuntimeError(sol.message)
    h0,v0 = flow(start,contrast,lattice)
    h,v = flow(sol.y[:,-1],contrast,lattice)
    return (contrast,b,k,int(lattice),np.degrees(np.arctan2(v[1],v[0])),
            sol.t[-1]-12/v0[0],abs(h/h0-1))


def axial_k(u):
    return (2*u-np.roll(u,1)-np.roll(u,-1))/6


def dark(n,rho=RHO):
    # Odd periodic extension, zeros at 0 and n/2. Keep the chemical potential fixed.
    if n%2:
        raise ValueError('even period required')
    mu = response(rho,30,100)
    def extend(v):
        return np.r_[0.,v,0.,-v[::-1]]
    def residual(v):
        u = extend(v)
        return (axial_k(u)+(response(u*u,30,100)-mu)*u)[1:n//2]
    guess = np.sqrt(rho)*np.ones(n//2-1)
    result = root(residual,guess,tol=1e-11)
    if not result.success or result.x.min()<=0:
        raise RuntimeError(result.message)
    return extend(result.x)


def save(name,header,rows):
    with open('docs/'+name+'.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(header.split())
        out.writerows(rows)


if __name__ == '__main__':
    save('acoustic_clocks','rho speed acoustic_ratio lapse_ratio n256 n16 n8',
         (clocks(r) for r in (RHO/2,RHO,RHO*1.5,2*RHO,.01,.02)))
    save('acoustic_rays','contrast impact k lattice angle_deg delay energy_error',
         (ray(a,b,k,l) for a in (-.5,0,.5) for b in (-1,0,1,2)
          for k,l in ((.05,False),(.05,True),(.25,True),(.5,True))))
    u = dark(256)
    save('acoustic_wall','x amplitude density local_speed',
         ((i,z,z*z,speed(z*z)) for i,z in enumerate(u)))
