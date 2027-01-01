"""Doppler shift and counterpropagation on current-carrying DNLS states."""
import numpy as np
from acoustic import RHO, save
from collective import alpha
from saturable import evolve


def branch(q,k):
    e = np.cos(q)*(1-np.cos(k))/3
    shift = -np.sin(q)*np.sin(k)/3
    gap = np.sqrt(e*(e+alpha(RHO)))
    return shift,gap


def velocities(q,k):
    e = np.cos(q)*(1-np.cos(k))/3
    _,gap = branch(q,k)
    v = -np.sin(q)*np.cos(k)/3
    c = np.cos(q)*np.sin(k)*(2*e+alpha(RHO))/(6*gap)
    return v-c,v+c


def measure(j,m,n=192,dt=.05,duration=40):
    q,k = 2*np.pi*np.array([j,m])/n
    x,y,z = np.indices((n,2,2))
    carrier = (-1.)**(x+y+z)*np.exp(1j*q*x)
    u = np.sqrt(RHO)*carrier*(1+1e-6*np.cos(k*x))
    for t,v in evolve(u,30,100,dt,duration):
        pass
    value = ((abs(v)**2/RHO-1)*np.exp(-1j*k*x)).mean()/1e-6
    shift,gap = branch(q,k)
    exact = np.exp(-1j*shift*t)*np.cos(gap*t)
    speed = np.sqrt(alpha(RHO)*np.cos(q)/6)
    return (j,m,q,k,-np.sin(q)/3,speed,*velocities(q,k),value.real,value.imag,
            exact.real,exact.imag,abs(value-exact))


if __name__ == '__main__':
    save('moving_sound','j m q k flow sound group_minus group_plus real imag predicted_real predicted_imag error',
         (measure(j,m) for j in (0,8,16,-16,24) for m in (1,4,16,32)))
