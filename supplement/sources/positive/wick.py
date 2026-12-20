"""Exact ordered charge record contractions. Requires SymPy.
A transfer (a,b,v,u) is c_b^dag(u)c_a(v). Scalars can go into u.
Cell vectors are in local orbital order. word is chronological.
"""
import sympy as s
from math import prod
from fermion import move
from itertools import accumulate,product
from collections import defaultdict
def perm_sign(L):
    return (-1)**sum(a>b for i,a in enumerate(L) for b in L[i+1:])
def wick(sizes,r,word,root=None):
    offsets=list(accumulate([0]+sizes))
    if root is not None:
        assert all(sum((root>>(offsets[c]+i))&1 for i in range(d))==r[c] for c,d in enumerate(sizes))
    rows=[(b,s.Matrix(u)) for a,b,v,u in reversed(word)]
    cols=[(a,s.Matrix(v)) for a,b,v,u in reversed(word)]
    val=perm_sign([i for i,u in rows])*perm_sign([j for j,v in cols])
    for c,d in enumerate(sizes):
        R=[(i,u) for i,(k,u) in enumerate(rows) if k==c]
        C=[(j,v) for j,(k,v) in enumerate(cols) if k==c]
        if len(R)!=len(C):return 0
        def det(n):
            return s.Matrix(len(R),len(C),lambda a,b:
                (C[b][1].H*(n-int(R[a][0]>C[b][0])*s.eye(d))*R[a][1])[0]).det()
        if root is not None:
            val*=det(s.diag(*[(root>>(offsets[c]+i))&1 for i in range(d)]))
        else:
            z=s.Symbol('z')
            ys=[(1+t)**d*det(s.eye(d)*s.Rational(t,1+t)) for t in range(d+1)]
            val*=s.interpolate(list(enumerate(ys)),z).expand().coeff(z,r[c])
    return s.expand(val)
def direct(sizes,x,word):
    o=list(accumulate([0]+sizes))
    m={x:1}
    for a,b,v,u in word:
        n=defaultdict(int)
        for y,val in m.items():
            for i,p in enumerate(v,o[a]):
                for j,t in enumerate(u,o[b]):
                    if y>>i&1 and not y>>j&1:
                        h,sign=move(y,i,j)
                        n[h]+=val*sign*s.conjugate(p)*t
        m=n
    return s.expand(m.get(x,0))
def check(sizes,links,q):
    g={}
    for a,b,v,u in links:g[a,b]=(a,b,v,u);g[b,a]=(b,a,u,v)
    o=list(accumulate([0]+sizes))
    counts=defaultdict(int);tested=0
    for n in range(2,q+1,2):
        for e in product(g,repeat=n):
            if sorted(a for a,b in e)!=sorted(b for a,b in e):continue
            w=[g[p] for p in e];tot=defaultdict(int)
            for x in range(1<<o[-1]):
                r=tuple(sum(x>>i&1 for i in range(o[c],o[c+1])) for c in range(len(sizes)))
                # Skip charge-forbidden records
                d=list(r)
                for a,b in e:
                    d[a]-=1;d[b]+=1
                    if d[a]<0 or d[b]>sizes[b]:break
                else:
                    y=direct(sizes,x,w)
                    assert y==wick(sizes,r,w,x)
                    tot[r]+=y;tested+=1
            for r,y in tot.items():
                assert wick(sizes,r,w)==y
                counts[int(s.sign(y))]+=1
    print(sizes,links,'fixed roots',tested,'class signs',dict(counts),flush=True)
    return counts
if __name__=='__main__':
    assert check([1,2,1],[(0,1,[1],[1,s.I]),(1,2,[1,-s.I],[1])],6)[-1]==0
    assert check([1,2,1],[(0,1,[1],[1,s.I]),(1,2,[2,s.I],[1])],6)[-1]==0
    assert check([1,1,1,1],[(0,b,[1],[1]) for b in [1,2,3]],6)[-1]>0
