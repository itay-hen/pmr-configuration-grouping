"""Exact tests with a sparse Fock oracle. Direct calculation involves no Wick formula."""
from itertools import combinations
from collections import defaultdict
from math import comb
from criterion import criterion
import sympy as s

def trace(ds,links,word,n):
    # Signed 1-based link indices, negative means reverse
    D=sum(ds);offset=[sum(ds[:i]) for i in range(len(ds))]
    modes={}
    for j,(a,b,u,v) in enumerate(links,1):
        modes[j]=[(offset[a]+i,offset[b]+k,s.conjugate(x)*y) for i,x in enumerate(u) for k,y in enumerate(v) if x and y]
        modes[-j]=[(q,p,s.conjugate(h)) for p,q,h in modes[j]]
    vals={}
    for sites in combinations(range(D),n):
        root=sum(1<<i for i in sites)
        m={root:1}
        for j in word:
            d=defaultdict(int)
            for x,y in m.items():
                for i,k,h in modes[j]:
                    if x>>i&1 and not x>>k&1:
                        a,b=sorted((i,k))
                        parity=(x&((1<<b)-(2<<a))).bit_count()%2
                        d[x^(1<<i)^(1<<k)]+=(-1)**parity*h*y
            m={x:s.expand(v) for x,v in d.items() if v}
            if not m:break
        if root in m:vals[sites]=m[root]
    return s.expand(sum(vals.values())),vals
def star(v):
    return [len(v[0])]+[1]*len(v),[(i+1,0,[1],u) for i,u in enumerate(v)]
def full(k,singular=False):
    ds=[1,1,k-int(singular),1,1]+[1]*(k-2)
    p=[[int(j==i-1 or j==i) for j in range(ds[2])] for i in range(k)]
    L=[(0,1,[1],[1]),(1,2,[1],p[0]),(3,2,[1],p[-1]),(4,3,[1],[1])]
    L+=[(i+4,2,[1],p[i]) for i in range(1,k-1)]
    return ds,L
def compressed(k,r):
    core=[2,1,3,-3,2,-2,-1,-4,-3,3,-2,4]
    ids=list(range(5,k+3))
    sweeps=(ids+[-j for j in reversed(ids)])*r
    return [t for e in core for t in ([e]+(sweeps if abs(e) in (2,3) else []))]
def check():
    I=s.I
    for u in ([[1,0],[1,I],[1,2*I]],[[1,0],[1,I],[1,1]]):
        ds,L=star(u)
        a=trace(ds,L,[1,-2,2,-3,3,-1],1)[0]
        b=trace(ds,L,[1,-2,3,-1,2,-3],2)[0]
        print('triangle',a,b)
        assert b==-a and not criterion(ds,L)['ok']
    ds,L=star([[1,0,0],[1,I,2],[0,1,0],[0,0,1]])
    T=trace(ds,L,[1,2,-2,-3,2,3,-2,-4,2,-1,4,-2],2)[0]
    print('claw 3+0',T);assert T==-4
    ds=[3,1,2,1,1];L=[(1,0,[1],[1,0,0]),(2,0,[1,I],[2,I,1]),(3,0,[1],[0,1,0]),(2,4,[1,2],[1])]
    T=trace(ds,L,[1,2,-2,-3,3,4,-2,2,-1,-4],2)[0]
    print('claw 2+1',T);assert T==-4*5*2
    for k in (4,5,6):
        ds,L=star([[int(j==i or j==(i+1)%k) for j in range(k)] for i in range(k)])
        order=[2,1]+list(range(3,k+1))
        w=lambda order:[j for i in order for j in (i,-(i%k+1))]
        a,b=trace(ds,L,w(range(1,k+1)),1)[0],trace(ds,L,w(order),2)[0]
        print('local cycle',k,a,b);assert (a,b)==(1,-1)
    for k in (3,4,5):
        # Between adjacent through links insert one folded edge in each cell.
        ds=[2]*k+[1]*k
        L=[(i,(i+1)%k,[0,1],[1,0]) for i in range(k)]+[(k+i,i,[1],[1,1]) for i in range(k)]
        W=lambda order:[j for i in order for j in (i+1,-(k+1+(i+1)%k),k+1+(i+1)%k)]
        a=trace(ds,L,W(range(k)),1)[0]
        # The second mover is site 0. Refresh at its target site 1 after arrival.
        b=trace(ds,L,W([1,0]+list(range(2,k))),2)[0]
        print('mixed cycle',k,a,b);assert b==-a and a!=0
    for k in range(2,8):
        ds,L=full(k)
        assert not criterion(ds,L)['ok']
        assert criterion(*full(k,True))['ok']
        for r in [1]:
            word=compressed(k,r)
            a=trace(ds,L,word,k+1)[0]
            if a<0:break
        print('rank obstruction',k, 'N',k+1,'length',len(word),'trace sign',s.sign(a),flush=True)
        assert a<0
    ds,L=star([[1,1],[2,1]])
    assert criterion(ds,L)['ok']
    a,d=trace(ds,L,[1,-1,-2,2],2)
    print('root split',a,d);assert min(d.values())<0 and a>=0
if __name__=='__main__':check()
