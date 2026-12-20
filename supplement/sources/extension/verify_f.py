from fermion import *
from collections import Counter
from math import comb
def check(sizes,edges,N,Q):
    C=Cells(sizes,edges)
    ctr=Counter();totals=Counter();example=None
    for x,w,s in C.closed(N,Q):
        ctr['walks']+=1
        if s<0:ctr['negative']+=1
        y,v=C.partner(x,w)
        assert C.partner(y,v)==(x,w)
        assert y==x and C.label(x,w)==C.label(y,v)
        assert all(Counter(t[i] for t in w)==Counter(t[i] for t in v) for i in [0,1])
        z=y;r=1
        for a,b in v:
            z,u=move(z,a,b);r*=u
        assert z==y
        if w==v:
            assert s==r==1
            ctr['fixed']+=1
        else:
            assert r==-s
            if s<0 and (example is None or len(example[1])>len(w)):example=(x,w,v)
        totals[C.label(x,w)]+=s
    # Independent multiplicity formula for unit hopping
    for (charge,w),s in totals.items():
        val=1
        for i,b in enumerate(sizes):
            a=[int(v==i) for u,v in w if i in (u,v)]
            if not a:val*=comb(b,charge[i]);continue
            if any(e==f for e,f in zip(a,a[1:])):
                val=0;break
            half=len(a)//2
            val*=comb(b-1,charge[i]-(1-a[0]))*b**half
        assert val==s
    print('cells',sizes,'N',N,'Q',Q,dict(ctr),'classes',len(totals),flush=True)
    if example:print('shortest negative and partner',example,flush=True)
if __name__=='__main__':
    check([1,3],[(0,1)],2,12)
    check([2,3],[(0,1)],2,8)
    check([1,3,1],[(0,1),(1,2)],3,8)
    check([2,2,2],[(0,1),(1,2)],3,6)
