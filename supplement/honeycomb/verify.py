"""12 sites. Independent full occupation matrices check contractions and traces."""
import numpy as np, subprocess
from make import edges
X=[x for x in range(4096) if x.bit_count()==4]
index={x:i for i,x in enumerate(X)}
def move(x,a,b,f):
    assert x>>a&1 and not x>>b&1
    y=x^(1<<a)
    sign=(-1)**((x%(1<<a)).bit_count()+(y%(1<<b)).bit_count()) if f else 1
    return y^(1<<b),sign
def G(V,f,all_bonds):
    M=np.zeros((len(X),len(X)))
    for i,x in enumerate(X):
        for a,b in edges(2)[:18 if all_bonds else 12]:
            if ((x>>a)^(x>>b))&1:
                M[i,i]+=V/2
                y,s=move(x,a,b,f) if x>>a&1 else move(x,b,a,f)
                M[index[y],i]=s
    return M
def generate(seed):
    rng=np.random.default_rng(seed)
    out=[]
    for b in [1,2,3]:
        for length in [0,2,2,4,6,8]:
            orders=[1,-1]*(length//2)+[0]*(length//2)
            rng.shuffle(orders)
            marks=[]
            for t,h in zip(sorted(rng.uniform(0,b,len(orders))),orders):
                i,j=edges(2)[rng.integers(12,18)]
                if i>=6:i,j=j,i
                if h<0 or (not h and rng.uniform()<.5):i,j=j,i
                marks.append((float(t),i,j,int(h!=0)))
            out.append((b,marks))
    return out
def direct(beta,events,f,w,U):
    K=np.eye(len(X))
    t0=0
    for t,a,b,h in events:
        K=U@(np.exp((t-t0)*w)[:,None]*(U.T@K))
        T=np.zeros_like(K);t0=t
        for i,x in enumerate(X):
            if x>>a&1 and not x>>b&1:
                y,s=move(x,a,b,f) if h else (x,1)
                T[index[y]]=s*K[i]
        K=T
    return np.exp((beta-t0)*w)@np.diag(U.T@K@U)
for V in [1,2,3]:
    rec=generate(174+V)
    inputs=''.join(str(b)+' '+str(len(e))+'\n'+''.join(' '.join(map(str,m))+'\n' for m in e) for b,e in rec)
    Y=np.fromstring(subprocess.check_output(['./cross',str(V)],input=inputs,text=True),sep=' ').reshape(-1,2)
    data=np.loadtxt('run2%d.txt'%V)
    for f in [0,1]:
        w,U=np.linalg.eigh(G(V,f,False))
        actual=np.array([direct(b,e,f,w,U) for b,e in rec])
        error=max(abs(actual-Y[:,f])/np.maximum(abs(Y[:,0]),1.e-13))
        eig=np.linalg.eigvalsh(G(V,f,True));d=0.
        for b in [1,2,3]:
            part=data[data[:,0]==b]
            z=part[:,3+f]@part[:,2]/256
            d=max(d,abs(z/np.exp(b*eig).sum()-1))
        print(V,f,"max record error / unsigned",error,"relative trace error",d,flush=True)
        assert error<1e-6 and d<2e-12

