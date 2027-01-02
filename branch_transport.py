"""Matched localized initial data in periodic boxes of different sizes."""
import csv
from multiprocessing import Pool
import numpy as np
from branch_motion import density,impulse,prepare,motion,charge,project

H = .5


def taper(z):
    n = z.shape[1]
    i = np.arange(n)
    edge = np.minimum(i,n-1-i)
    m = np.minimum(np.minimum(edge[:,None,None],edge[None,:,None]),edge[None,None,:])
    surface = z[:,m==0]
    vacuum = np.linalg.eigh(surface@surface.conj().T)[1][:,-1,None,None,None]
    overlap = (vacuum.conj()*z).sum(0)
    if abs(overlap[m<4]).min()<.5:
        raise ValueError('boundary is far from common vacuum')
    aligned = z*np.exp(-1j*np.angle(overlap))
    w = .5-.5*np.cos(np.pi*np.clip((m-1)/3,0,1))
    u = vacuum+w*(aligned-vacuum)
    return u/np.linalg.norm(u,axis=0),vacuum


def embed(u,v,vacuum,n):
    size = u.shape[1]
    if n<size or (n-size)%2:
        raise ValueError('incompatible box')
    a = (n-size)//2
    box = (slice(None),)+(slice(a,a+size),)*3
    z = np.broadcast_to(vacuum,(2,n,n,n)).copy()
    w = np.zeros_like(z)
    z[box],w[box] = u,v
    return z,w


def translation(z,axis=1):
    def neighbor(s):
        u = np.roll(z,s,axis)
        return u*np.exp(-1j*np.angle((z.conj()*u).sum(0)))
    return project(z,(neighbor(1)-neighbor(-1))/(2*H))


def run(job):
    base,n,kind,speed,dt = job
    u,vacuum = taper(base)
    if kind=='native':
        if n!=base.shape[1]:
            raise ValueError('native profile requires original volume')
        u = base
    v = impulse(u,H,.05,8) if kind=='kick' else speed*translation(u)
    z,v = embed(u,v,vacuum,n)
    kinetic = 2*H**3*np.vdot(v,v).real
    ref = density(z,np.zeros_like(z),H)
    total = ref.sum()+kinetic
    r = H*np.minimum(np.arange(n),n-np.arange(n))
    ball = np.fft.fftn(sum(x*x for x in np.ix_(r,r,r))<=16)
    phase = np.exp(2j*np.pi*np.arange(n)/n)
    drift = 0.
    rows = []
    for t,a,b,(e2,e4,l,f) in motion(z,v,dt,24,H):
        energy = e2+e4+2*H**3*np.vdot(b,b).real
        drift = max(drift,abs(energy/total-1))
        if t%2:
            continue
        d = density(a,b,H)
        ft = np.fft.fftn(d)
        core = np.fft.ifftn(ft*ball).real.max()/energy
        corr = np.fft.ifftn(ft*np.fft.fftn(ref).conj()).real
        fit = corr.max()/(np.linalg.norm(d)*np.linalg.norm(ref))
        shift = np.unravel_index(corr.argmax(),corr.shape)[0]
        x = H*((shift+n//2)%n-n//2)
        moment = phase@d.sum(axis=(1,2))/energy
        if not t:
            origin = moment
        dx = np.angle(moment/origin)*n*H/(2*np.pi)
        q,err = charge(a)
        rows.append((n,kind,speed,dt,t,kinetic,energy,drift,q,err,core,fit,
                     dx,x,abs(moment),l,f))
    return rows


HEADER = 'n kind speed dt t kinetic0 energy drift q gauge_error core fit dx shift moment overlap flux'
JOBS = [(n,kind,s,.0625) for n in (48,40,32) for kind,s in
        [('move',.2),('move',-.2),('rest',0.),('kick',0.)]]
JOBS += [(40,'move',s,.0625) for s in (.1,-.1,.3,-.3)]
JOBS += [(40,'move',s,.03125) for s in (.2,-.2)]


NATIVE = [(32,'native',s,.0625) for s in (0.,.1,-.1,.2,-.2,.3,-.3,.01,-.01,.025,-.025,.05,-.05)]


def save(z,jobs=JOBS,path='docs/branch_transport.csv'):
    with Pool(6) as pool,open(path,'w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(HEADER.split())
        for rows in pool.imap(run,[(z,*job) for job in jobs],1):
            out.writerows(rows)
            f.flush()


if __name__=='__main__':
    z = prepare(32,1.,1)
    save(z)
    save(z,NATIVE,'docs/branch_native.csv')
