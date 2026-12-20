"""Independent replicas for uncertainty. Reads either the raw measurements or their compressed copy."""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
P=Path(__file__).resolve().parent
archive=P/'chains.npz'
sizes=[1,2,4,8,16,32]
def collect():
    vals={}
    for n in sizes:
        for s in range(5):
            a=np.stack([np.loadtxt(P/'traces'/f'{n}_{s}_{r}.dat') for r in range(8)])
            assert a.shape==(8,6000 if n<16 else 4000 if n==16 else 2500,3)
            vals[f'x{n}_{s}']=a[:,:,0];vals[f'acc{n}_{s}']=a[:,:,1:].astype(np.uint16)
    np.savez_compressed(archive,**vals)
def bridge(u,v):
    # Both ensembles supply equal numbers. Solve the bounded two-ensemble identity.
    fun=lambda a:expit(.1*u-a).mean()-expit(a-.1*v).mean()
    return brentq(fun,-100,100)
def summary(x):
    return '%.9g +/- %.3g'%(x.mean(),x.std(ddof=1)/np.sqrt(len(x)))
if __name__=='__main__':
    if (P/'traces'/'32_3_7.dat').exists(): collect()
    data=np.load(archive)
    for n in sizes:
        q=np.stack([data[f'x{n}_{s}'] for s in range(5)])
        r,t=q.shape[1:]
        rlogs=np.array([sum(bridge(q[i,k],q[i+1,k]) for i in range(4)) for k in range(r)])
        y=.4*q[-1]/(6*n)
        m=y.mean(1)
        a=data[f'acc{n}_4'].mean((0,1))/[n,8*n]
        print('N',n,'samples',r*t,'logZ',summary(rlogs),'ratio',np.exp(rlogs.mean()),'interaction',summary(m),'accept',a)
        print('half shift',summary(y[:,:t//2].mean(1)-y[:,t//2:].mean(1)),'start shift',summary(m[::2]-m[1::2]))
        print('batch SEs and variance inflation')
        for d in [25,100,250,500]:
            b=y.reshape(-1,d).mean(1)
            print(d,b.std(ddof=1)/np.sqrt(len(b)),d*b.var(ddof=1)/y.var(ddof=1))
        # Coupling at g=0.2, independent test of the one-block calculation
        print('midpoint interaction',summary(q[2].mean(1)*.2/(6*n)))
        print('forward reverse differences per step')
        for i in range(4):
            print(i,summary(np.log(np.exp(.1*q[i]).mean(1))+np.log(np.exp(-.1*q[i+1]).mean(1))))
