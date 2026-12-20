"""Separate component midpoints for the stronger condition in Section 3."""
from fold import *
from itertools import product
def valid_local(M,c):
    return c['status']=='square cure' and all(linear(M.f,p&S)==0 for p in c['residual'] for S in c['components'])
def local_class(M,c,x,w):
    assert valid_local(M,c) and M.run(x,w)[0]==x
    comps=c['components'];seq=idx(M,comps,w);w=tuple(w)
    subs=[tuple(i for i in w if S>>i&1) for S in comps]
    if any(len(a)%2 or M.run(x,a)[0]!=x for a in subs):
        return classify(M,c,x,w,force_pair=True)
    return 'local',(x,seq,tuple(M.run(x,a[:len(a)//2])[0] for a in subs))
def local_weight(M,c,x,seq,mids,g):
    val=1
    for j,mid in enumerate(mids):
        sub=(j,)*seq.count(j)
        val*=weight(M,c,x,sub,mid,g)
    return val
if __name__=='__main__':
    M=Model(3,[(1,0,0),(2,0,0),(4,0,0),(7,4,0)],[])
    c=certificates(M);assert valid_local(M,c)
    g=[1,2,3,4];sums=defaultdict(complex);pairs=0
    for q in range(1,7):
        for w in product(range(M.m),repeat=q):
            if M.run(0,w)[0]:continue
            for x in range(1<<M.n):
                k,y=local_class(M,c,x,w)
                a=1j**M.run(x,w)[1]
                if k=='local':
                    for i in w:a*=g[i]
                    sums[y]+=a
                else:
                    assert local_class(M,c,*y)==(k,(x,w))
                    assert a==-1j**M.run(*y)[1]
                    pairs+=1
    for key,val in sums.items():assert val==local_weight(M,c,*key,g)
    print('components',c['components'],'local classes',len(sums),'walks in pairs',pairs)
