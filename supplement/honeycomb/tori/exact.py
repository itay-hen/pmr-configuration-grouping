import numpy as np,itertools,subprocess,sys
from geometry import sh
from scipy.linalg import eigvalsh
v=2.
def mats(n,N,bs):
    L=6*n;B=[(6*r+j,6*r+(j+1)%6) for r in range(n) for j in range(6)]+[(6*r+2*k,6*sh(n,r,k)+(2*k+3)%6) for r in range(n) for k in range(3)]
    S=list(itertools.combinations(range(L),N));I={s:i for i,s in enumerate(S)};G=np.zeros((len(S),)*2);G0=G.copy()
    for c,s in enumerate(S):
        for i,j in B:
            a,b=i in s,j in s
            if a==b:continue
            G[c,c]+=v/2;G0[c,c]+=v/2
            f,t=(i,j) if a else (j,i);l=list(s);l[l.index(f)]=t
            inv=sum(l[x]>l[y] for x in range(N) for y in range(x+1,N));u=I[tuple(sorted(l))];G[u,c]+=(-1)**inv;G0[u,c]+=1
    return eigvalsh(G),eigvalsh(G0)

def exact2(n,N,b):
    e,e0=mats(n,N,None);w=np.exp(b*(e0-e0[-1]));return np.exp(b*(e-e0[-1])).sum()/w.sum(),b*(e0*w).sum()/w.sum()
