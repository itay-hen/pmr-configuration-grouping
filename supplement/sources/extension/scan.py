from itertools import combinations
from collections import defaultdict
from math import comb
def graph(L,N,edges=None):
 if edges is None:edges=[(i,(i+1)%L) for i in range(L)]
 states=[sum(1<<i for i in x) for x in combinations(range(L),N)]
 out={}
 for x in states:
    hops=[]; c=0
    for i,j in edges:
        a=x>>i&1;b=x>>j&1;c+=a*b
        if a==b:continue
        u,v=sorted((i,j))
        parity=(x&((1<<v)-(2<<u))).bit_count()%2
        hops.append((x^(1<<i)^(1<<j),(-1)**parity))
    out[x]=(c,hops)
 return out
def check(L,N,q,mode='hist',edges=None):
 g=graph(L,N,edges);stat=defaultdict(int); unsigned=defaultdict(int)
 code={r:(q+2)**c for r,(c,h) in g.items()}
 roots=list(g)
 if edges is None:
    seen=set();roots=[]; mult={}
    for r in g:
        if r in seen:continue
        orbit={((r<<i)&((1<<L)-1))+(r>>(L-i)) for i in range(L)}
        seen.update(orbit); mult[r]=len(orbit);roots.append(r)
 for r in roots:
    d={(r,code[r]):1}
    for k in range(1,q+1):
        nxt=defaultdict(int)
        for (x,h),s in d.items():
            if not s:continue
            for y,b in g[x][1]:
                hh=h+code[y] if mode=='hist' else h*(N+1)+g[y][0]
                nxt[y,hh]+=s*b
                if y==r:stat[k,hh]+=s*b*(mult[r] if edges is None else 1)
        d=nxt
 lo=min(stat.values())
 if lo<0:
    k,h=min(x for x,t in stat.items() if t<0)
    return k,stat[k,h],[(h//(q+2)**i)%(q+2) for i in range(N+1)] if mode=='hist' else [h//(N+1)**i%(N+1) for i in range(k)]
 return 'positive',len(stat)
if __name__=='__main__':
 for L in range(8,13,2):
    for N in [4]:
        print(L,N,check(L,N,min(20,2*L+2)),flush=True)
