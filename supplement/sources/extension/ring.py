"""Two particles on an even ring. The entire distance word and exact root are fixed."""
from scan import graph
from functools import lru_cache
from math import comb
def radial(L,x):
    a,b=[i for i in range(L) if (x>>i)&1]
    return min(b-a,L-b+a)
def formula(L,ds,fermion=True):
    assert L%2==0 and L>=4 and ds[-1]==ds[0]
    h=L//2;n=len(ds)-1
    assert all(1<=x<=h for x in ds)
    if not n:return 1
    if any(abs(a-b)!=1 for a,b in zip(ds,ds[1:])):return 0
    r=ds[:-1].count(h)
    # even n. k projection onto odd characters when visiting h.
    total=0
    for j in range(n+1):
        if (n-2*j)%(L if r else 2*L):continue
        s=(-1 if fermion and r and ((n-2*j)//L)%2 else 1)
        total+=s*comb(n,j)
    return total*(2**(r-1+(ds[0]==h)) if r else 1)
def compiler(L,root,d):
    g=graph(L,2); radialmap={x:radial(L,x) for x in g}
    q=len(d)-1
    assert d[0]==d[-1]==radialmap[root]
    @lru_cache(None)
    def options(i,x):return sorted((y,s) for y,s in g[x][1] if radialmap[y]==d[i+1])
    @lru_cache(None)
    def count(i,x,sign):
        if i==q:return int(x==root and sign==1)
        return sum(count(i+1,y,s*sign) for y,s in options(i,x))
    pos,neg=count(0,root,1),count(0,root,-1)
    assert pos-neg==formula(L,d) and pos+neg==formula(L,d,False)
    def get(rank,sgn):
        assert 0<=rank<count(0,root,sgn)
        w=[root]
        for i in range(q):
            for y,s in options(i,w[-1]):
                num=count(i+1,y,s*sgn)
                if rank<num:
                    w.append(y);sgn*=s;break
                rank-=num
        return tuple(w)
    def partner(w):
        sign=1
        for i,x in enumerate(w[:-1]):sign*=dict(options(i,x))[w[i+1]]
        target=sign;rank=0
        for i,x in enumerate(w[:-1]):
            for y,s in options(i,x):
                if y==w[i+1]:target*=s;break
                rank+=count(i+1,y,s*target)
        if rank<neg:return get(rank,-sign)
        return tuple(w)
    return pos,neg,get,partner
if __name__=='__main__':
    for L in (4,6,8,10,12,14,16):
        limit=16;words=0;negative=0;tested=0
        def enum(d,r):
            if len(d)>1 and d[0]==d[-1]:yield tuple(d)
            if len(d)<=r:
                if d[-1]<L//2:yield from enum(d+[d[-1]+1],r)
                if d[-1]>1:yield from enum(d+[d[-1]-1],r)
        for a in range(1,L//2+1):
            for d in enum([a],limit):
                assert formula(L,d)>=0
                words+=1
                if (words%79 and len(d)>9 and not (L<=8 and len(d)<=11)):continue
                p,m,get,partner=compiler(L,1+(1<<a),d);tested+=1
                if m:
                    negative+=m
                    for rank in set([0,m//2,m-1]):
                        w=get(rank,-1)
                        assert partner(partner(w))==w and partner(w)!=w
        print(L,words,'radial words,',tested,'direct checks,',negative,'negative walks in checked fibers',flush=True)
    L=8;d=[1,2,3,4,3,2,3,2,1]
    p,m,get,partner=compiler(L,3,d)
    print('example',d,p,m,get(0,-1),partner(get(0,-1)))
