import numpy as np,glob
B=[1,1.5,2];Ns=[3,4,7,9,12];out={}
def pr(x,e):
    d=max(0,int(np.ceil(-np.log10(e)))+1) if e<1 else 1
    if round(e*10**d)>=100:d-=1
    return f'{x:.{d}f}({round(e*10**d)})'
rng=np.random.default_rng(3);D={}
for b in B:
    for n in Ns:
        z=np.loadtxt(f'data/{n}_{b}.txt');d=np.stack([z[z[:,0]==c][:,1:] for c in range(8)]);C,K=d.shape[:2]
        def est(z):s=z[...,0].mean();q=z[...,1].mean();return np.array([s,q,s/q])
        v=est(d);c=d.mean(1);jc=np.array([est(np.delete(c,i,0)) for i in range(C)]);ec=((C-1)*jc.var(0))**.5
        f=d.reshape(-1,d.shape[2]);jb=np.array([est(np.delete(f,i,0)) for i in range(len(f))]);eb=((len(f)-1)*jb.var(0))**.5
        D[b,n]=(v,np.maximum(ec,eb));print(b,6*n,C,'s0 %.5f Dm/D0 %.5f sm %.5f'%tuple(v),'err',D[b,n][1].round(5),'chain/block',(ec/eb).round(2),'neg %.3f sweeps %.1f'%(d[...,2].mean(),d[...,5].mean()))
for b in B:
    for n in Ns[1:]:
        v,e=D[b,n];print(b,6*n,'decay per site (1e-2): raw %.3f(%.3f) grouped %.3f(%.3f) gain %.3f(%.3f)'%sum(((-np.log(v[k])/6/n*100,e[k]/v[k]/6/n*100) for k in(0,2,1)),()))
