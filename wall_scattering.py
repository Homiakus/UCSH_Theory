"""Linearized DNLS test of transmission through a zero of the envelope."""
import numpy as np
from scipy.sparse import diags, bmat
from scipy.sparse.linalg import expm_multiply
from acoustic import RHO, alpha, dark, save
from saturable import response


def crossing(u,k,width=16,check=None):
    n = len(u)
    x = np.arange(n)-n//2
    p = u*u
    km = diags([np.ones(n-1)*(-1/6),np.ones(n)/3,np.ones(n-1)*(-1/6)],
               [-1,0,1],shape=(n,n),format='lil')
    km[0,-1] = km[-1,0] = -1/6
    lm = km.tocsr()+diags(response(p,30,100)-response(RHO,30,100))
    lp = lm+diags(60*p/(1+100*p)**2)
    op = bmat([[None,-lm],[lp,None]],format='csr')
    q = 2*np.pi*np.fft.fftfreq(n)
    e = (1-np.cos(q))/3
    b = -np.sin(k*(x+64))*np.exp(-.5*((x+64)/width)**2)
    a = np.fft.ifft(-1j*np.sign(q)*np.sqrt(e/(e+alpha(RHO)))*np.fft.fft(b)).real
    eps = (1-np.cos(k))/3
    velocity = (2*eps+alpha(RHO))*np.sin(k)/(6*np.sqrt(eps*(eps+alpha(RHO))))
    t = 128/velocity
    av,bv = np.split(expm_multiply(op*t,np.r_[a,b]),2)
    if check is not None:
        step,amplitude = check
        steps = round(t/step)
        step = t/steps
        phase = np.exp(1j*step*e)
        # Exact staggered-envelope equation in the rotating frame.
        def propagate(v):
            for _ in range(steps):
                v *= np.exp(.5j*step*(response(abs(v)**2,30,100)-response(RHO,30,100)))
                v = np.fft.ifft(phase*np.fft.fft(v))
                v *= np.exp(.5j*step*(response(abs(v)**2,30,100)-response(RHO,30,100)))
            return v
        v = amplitude*(a+1j*b)
        diff = (propagate(u+v)-propagate(u-v))/(2*amplitude)
        error = np.linalg.norm(diff-av-1j*bv)/np.linalg.norm(av+1j*bv)
        return (n,k,step,amplitude,error)
    def density(y,z):
        return y*(lp@y)+z*(lm@z)
    energy = density(a,b).sum()
    final = density(av,bv)/energy
    return (n,k,width,t,final[x < -16].sum(),final[abs(x)<=16].sum(),
            final[x>16].sum(),final.sum()-1)


if __name__ == '__main__':
    rows = []
    for n in (512,768):
        wall = dark(n)
        for label,u in [('flat',np.full(n,np.sqrt(RHO))),('wall',wall)]:
            for k in (.25,.4,.6):
                rows.append((label,*crossing(u,k)))
    save('wall_scattering','profile n k width t left core right drift',rows)

    wall = dark(512)
    save('wall_check','n k dt amplitude relative_error',
         (crossing(wall,.4,check=(dt,amp)) for dt in (.1,.05,.025)
          for amp in (1e-5,1e-6)))
