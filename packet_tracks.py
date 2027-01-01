"""Finite-time site residence and two-packet scattering controls."""
import csv
import sys
import numpy as np
from self_trapping import frames


def residence(n, seed, dt, duration=360):
    z = 1 + .001*np.random.default_rng(seed).standard_normal((n,)*3)
    z /= np.linalg.norm(z)
    # Keep g/N fixed when increasing volume.
    g = z.size/4
    first = end = site = None
    longest = 0
    streak = np.zeros_like(z, dtype=int)
    error = mass_error = 0
    for t, u, p, e in frames(z, g, dt, duration):
        energy = (e*abs(np.fft.fftn(u))**2).mean()-g*(p*p).sum()/2
        if t == 0:
            start = energy
        error = max(error,abs(energy-start))
        mass_error = max(mass_error,abs(p.sum()-1))
        high = p*z.size >= 8
        streak = (streak+1)*high
        longest = max(longest, streak.max())
        if site is None and high.any():
            first, site = t, p.argmax()
        if site is not None and end is None and not high.flat[site]:
            end = t
    return (n,seed,dt,first,site,end,max(0,longest-1)*dt,
            bool(longest and streak.max() == longest), error, mass_error, streak.argmax())


def packet(x, sign, width, g=.8):
    k = .45
    return (np.sqrt(np.cos(k)/g)/width / np.cosh((x+sign*40)/width)
            * np.exp(1j*sign*k*x))


def match(z, ref):
    # Maximize coherent overlap over translations up to 12 sites.
    scores = [abs(np.vdot(np.roll(ref,j),z))**2/np.vdot(ref,ref).real
              for j in range(-12,13)]
    return np.argmax(scores)-12, max(scores)


def scattering(dt, g, angle, n=512):
    x = np.arange(n)-n//2
    a,b = packet(x,1,4), packet(x,-1,6)
    a,b = (v/np.hypot(np.linalg.norm(a),np.linalg.norm(b)) for v in (a,b))
    initial = a + np.exp(1j*angle)*b
    initial /= np.linalg.norm(initial)
    refs = []
    for v in (a,b):
        for _, u, _, _ in frames(v,g,dt,184):
            pass
        refs.append(u)
    best = -1
    error = 0
    for t,z,p,e in frames(initial,g,dt,184):
        energy = (e*abs(np.fft.fft(z))**2).mean()-g*(p*p).sum()/2
        if t == 0:
            start = energy
        error = max(error,abs(energy-start))
        mid = p[abs(x)<=8].sum()
        if mid > best:
            best, when = mid,t
    right = z*(x>=0)
    left = z*(x<0)
    dr, sr = match(right,refs[0])
    dl, sl = match(left,refs[1])
    return (n,dt,g,angle,when,best,x[abs(refs[0]).argmax()],
            x[abs(refs[1]).argmax()],x[np.argmax(abs(right))],
            x[np.argmax(abs(left))],dr,dl,sr+sl,np.linalg.norm(right)**2,
            np.linalg.norm(a)**2,error)


if __name__ == '__main__':
    with open(sys.argv[1],'w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('side seed dt first site exit longest_span reaches_end energy_error mass_error final_site'.split())
        for n in (4,8):
            for seed in range(3):
                for dt in (.04,.02,.01):
                    out.writerow(residence(n,seed,dt))
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('side dt g angle time_mid max_mid ref_R ref_L peak_R peak_L shift_R shift_L score mass_R input_R energy_error'.split())
    for dt in (.04,.02):
        for g in (0,.8):
            for angle in (0,np.pi/2,np.pi):
                out.writerow(scattering(dt,g,angle))
