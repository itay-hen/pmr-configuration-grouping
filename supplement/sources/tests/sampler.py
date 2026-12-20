"""Independent continuous-time importance samples and a grid heat-bath implementation.
Use --heat for a small demonstration. This is not the worst-case annealing schedule.
"""
import argparse
import numpy as np
from scipy.linalg import hadamard, expm
from exact import five

BETA=6.; GCOUP=.04; H=.3
T=five(); GR=T@T.T
L=np.block([[np.zeros((5,5)),np.eye(5)],[GR,np.zeros((5,5))]])
X=np.array([[0.,H],[H,0.]])
OBS=np.eye(10)[:,:5]-1/8
SIG=np.array([1.,-1.])
def field_matrix(n):
    assert n>0 and n&(n-1)==0
    return hadamard(8*n)[:5*n].astype(float)/np.sqrt(8*n)
def draw(weights, rng):
    c=np.cumsum(weights)
    return int(np.searchsorted(c,c[-1]*rng.random(),side='right'))
def transfer(gen,step,idle_ratio):
    # Flag every interval with >=1 actual jump. Final all-idle state counts m, not d.
    F=expm(step*gen)
    jump=F-np.eye(len(F))
    assert jump.min()>=0
    return F, jump, idle_ratio
def bridge(local, potential, rng):
    # Row-oriented directed lift. Conditional endpoint law by backward recursion.
    F,jump,ratio=local
    n,d=potential.shape
    p=np.exp(potential-potential.max(axis=1,keepdims=True))
    # incoming flag 0/1, current state, prescribed final state
    b=np.zeros((n+1,2,d,d)); b[n,1]=np.eye(d); b[n,0]=np.diag(ratio)
    for t in reversed(range(n)):
        b[t,1]=p[t,:,None]*(F@b[t+1,1])
        b[t,0]=p[t,:,None]*(b[t+1,0]+jump@b[t+1,1])
        b[t]/=b[t].max()
    root=draw(b[0,0].diagonal(),rng)
    here=root; flag=0
    out=np.empty(n,dtype=int)
    for t in range(n):
        out[t]=here
        if flag:
            here=draw(F[here]*b[t+1,1,:,root],rng)
        else:
            nxt=draw(np.r_[jump[here]*b[t+1,1,:,root],b[t+1,0,here,root]],rng)
            if nxt!=d:
                flag=1; here=nxt
    assert here==root
    return out
def heat(n,r,steps,rng):
    dt=BETA/r; w=field_matrix(n); m=8*n
    tr=transfer(L,dt,np.r_[np.ones(5),np.full(5,.6)])
    pr=transfer(X,dt,np.ones(2))
    x=np.concatenate([OBS[bridge(tr,np.zeros((r,10)),rng)] for _ in range(n)],axis=1)
    z=np.stack([SIG[bridge(pr,np.zeros((r,2)),rng)] for _ in range(m)],axis=1)
    for _ in range(steps):
        k=rng.integers(n+m)
        if k<n:
            sl=slice(5*k,5*(k+1))
            pot=dt*GCOUP*(z@w[sl].T@OBS.T)
            x[:,sl]=OBS[bridge(tr,pot,rng)]
        else:
            j=k-n
            pot=dt*GCOUP*(x@w[:,j])[:,None]*SIG
            z[:,j]=SIG[bridge(pr,pot,rng)]
        yield dt*np.sum((x@w)*z)
def order_data(A,ratio):
    # Free trace expansion. Tail cut after 100 for the parameters in this example.
    powers=[np.eye(len(A))]
    for i in range(1,101): powers.append(powers[-1]@A*(BETA/i))
    masses=np.array([np.trace(B) for B in powers]); masses[0]=sum(ratio)
    assert abs(masses.sum()-(np.trace(expm(BETA*A))-len(A)+sum(ratio)))<1e-10*masses.sum()
    return A,ratio,np.array(powers),masses/masses.sum()
def free_paths(data,size,rng):
    A,ratio,powers,probs=data
    counts=rng.choice(len(probs),size=size,p=probs)
    starts=np.empty(size,dtype=int)
    ids=[];times=[];states=[]
    for k in np.unique(counts):
        sub=np.flatnonzero(counts==k)
        p=ratio if k==0 else np.diag(powers[k])
        init=rng.choice(len(p),size=len(sub),p=p/p.sum())
        starts[sub]=init
        if k==0: continue
        ts=np.sort(rng.random((len(sub),k)),axis=1)*BETA
        here=init.copy()
        for j in range(k):
            rows=A[here]*powers[k-j-1].T[init]
            cs=np.cumsum(rows,axis=1)
            here=np.sum(cs<=rng.random(len(sub))[:,None]*cs[:,-1:],axis=1)
            ids.append(sub); times.append(ts[:,j]); states.append(here)
        assert np.all(here==init)
    if not ids: return starts,np.array([],int),np.array([]),np.array([],int)
    return starts,np.concatenate(ids),np.concatenate(times),np.concatenate(states)
def importance(n,samples,rng):
    # Sample exact free directed loops, integrate the interaction between
    # consecutive events. Antithetic probe inversion gives cosh(action).
    w=field_matrix(n); m=8*n
    tr=order_data(L,np.r_[np.ones(5),np.full(5,.6)])
    pr=order_data(X,np.ones(2))
    vals=[]
    for start in range(0,samples,max(8,4096//n)):
        size=min(samples-start,max(8,4096//n))
        a,ix,t,u=free_paths(tr,n*size,rng)
        z,iz,s,v=free_paths(pr,m*size,rng)
        # Integrate the probe field exactly once up to each active transition
        # using a sorted union of probe flips and block jumps, in a compiled loop.
        from kernel import actions
        energy=actions(w,a,z,ix,t,u,iz,s,v,OBS,BETA)
        vals.extend(np.cosh(GCOUP*energy))
    vals=np.array(vals)
    return np.log(vals.mean()),vals.std(ddof=1)/np.sqrt(samples)/vals.mean(),vals.mean()**2/np.mean(vals**2)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--heat',action='store_true')
    args=p.parse_args()
    if args.heat:
        for r in (8,32):
            y=np.array(list(heat(1,r,15000,np.random.default_rng(57+r))))[600:]
            b=y.reshape(-1,240).mean(1)
            print("grid",r,"derivative",b.mean(),"batch SE",b.std(ddof=1)/np.sqrt(len(b)))
    else:
        for n,num in [(1,100000),(4,40000),(16,20000),(64,10000)]:
            print(n,num,*importance(n,num,np.random.default_rng(173+n)),flush=True)
