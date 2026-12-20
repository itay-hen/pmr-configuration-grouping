"""Exhaustive verification of adaptive pure-hop windows."""
from itertools import product
from collections import Counter
def windows(n,edges,m):
    for x in range(1<<n):
        def rec(y,w,s,marks):
            if len(w)==2*m:
                if x==y:yield x,w,s,marks
                return
            for j,(a,b) in enumerate(edges):
                if (y>>a&1)==(y>>b&1): continue
                parity=(y&((1<<max(a,b))-(1<<(min(a,b)+1)))).bit_count()%2
                mark=((len(w),y&1),) if j==0 else ()
                yield from rec(y^(1<<a)^(1<<b),w+(j,),s*(-1 if parity else 1),marks+mark)
        yield from rec(x,(),1,())
for m in range(1,7):
    c=Counter();neg=0;fine=Counter()
    for x,w,s,marks in windows(4,[(0,1),(0,2),(0,3)],m):
        if len(set(w))==3:
            c[x]+=s;fine[x,marks]+=s;neg+=s<0
    for x in range(16):
        d=sum((x&1)!=(x>>j&1) for j in range(1,4))
        assert c[x]==d*(3**(m-1)-2**m+1)
    print("star",2*m,"negative walks",neg,"min fixed port and root",min(fine.values(),default=0))
    if m==3:assert min(fine.values())==0
for m in range(1,5):
    E=[(j,(j+1)%6)for j in range(6)]
    c=Counter();neg=0
    for x,w,s,marks in windows(6,E,m):
        if len(set(w))>=2:
            c[x]+=s;neg+=s<0
    for x in range(64):
        d=sum((x>>a&1)!=(x>>b&1) for a,b in E)
        assert c[x]>=d**m-d
    print("face",2*m,"negative walks",neg,"min nonempty signed",min(c.values(),default=0))

