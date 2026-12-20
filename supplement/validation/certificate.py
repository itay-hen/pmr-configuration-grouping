from itertools import combinations,product
import numpy as np
S=list(combinations(range(6),2))
T=np.zeros((6,15,15),dtype=int)
for j,(a,b) in enumerate([(1,2),(1,3),(2,4),(3,4),(0,1),(4,5)]):
 for k,x in enumerate(S):
  if a in x and b not in x:
   l=S.index(tuple(sorted(set(x)-{a}|{b})))
   T[j,k,l]=T[j,l,k]=(-1)**sum(a<i<b for i in x)
from math import isqrt,factorial
from fractions import Fraction as F
from functools import lru_cache
# All assertions that certify bounds use Python integers. Every interval (l,h)
# is in units of 1/Q. The NumPy arrays below use object for unbounded integers.
assert __debug__
Q=10**30
L=350
I=np.eye(15,dtype=object)*Q
C=abs(T).astype(object)
assert C.sum(0).sum(1).max()==6
z=(Q,0,3*Q//5,4*Q//5)
def root(l,h,d): # sqrt([l,h]/d)
    assert l<=h and h>=0
    return isqrt(max(l,0)*Q**2//d),isqrt(h*Q**2//d)+1
def trig(c,s):return ((c,c),(s,s))
alpha=trig(3*Q//5,4*Q//5)
def mul(a,b):return a[0]*b[0],a[1]*b[1]
def half(a,b,sgn): # cos and sin of half sum or difference, in first quadrant
    c=mul(a[0],b[0]);s=mul(a[1],b[1])
    l,h=(c[0]-s[1],c[1]-s[0]) if sgn==1 else (c[0]+s[0],c[1]+s[1])
    return root(Q**2+l,Q**2+h,2*Q**2),root(Q**2-h,Q**2-l,2*Q**2)
def grid(a,b,d):
    if d==0:return [a,b]
    mid=half(a,b,1)
    return grid(a,mid,d-1)[:-1]+grid(mid,b,d-1)
N=32
p=grid(alpha,trig(0,Q),5)
d=grid(trig(Q,0),alpha,5)
def corner(i,j):
    if i==0 and j==N:return tuple((x,x) for x in z)
    return half(p[i],d[j],-1)+half(p[i],d[j],1)
def trace(b,v,signed=False):
    assert 0<b<=16 and max(v)<=Q and min(v)>=0
    A=sum(k*M for k,M in zip(tuple(v)+(Q,Q),T.astype(object) if signed else C))
    assert all(isinstance(x,int) for x in A.flat)
    pos=A.clip(min=0)*b.numerator
    neg=(-A).clip(min=0)*b.numerator
    lo=hi=I
    for k in range(L,0,-1):
        denom=k*Q*b.denominator
        left=pos@lo
        right=pos@hi
        if signed:
            left-=neg@hi
            right-=neg@lo
        lo=I+left//denom
        hi=I-((-right)//denom)
    # ||beta A/Q||_infty <= 96. Scalar exponential-series tail per entry.
    assert 2*96**(L+1)*Q < factorial(L+1)
    lo=lo-1;hi=hi+1
    assert all(isinstance(x,int) for x in lo.flat) and (hi>=lo).all()
    g=[(b.numerator*int((lo*M).sum())//b.denominator,
       -((-b.numerator*int((hi*M).sum()))//b.denominator)) for M in C[:4]]
    return (int(lo.trace()),int(hi.trace())),g
def cert(b):
    base,g=trace(b,z)
    Z,_=trace(b,z,True)
    bins=[0]*5
    def prove(i,j,m,k):
        anchored=i==0 and j+m==N
        assert m>=2 and m%2==0
        v=z if anchored else tuple(x[0] for x in corner(i+m//2,j+m//2))
        (lo,hi),grad=(base,g) if anchored else trace(b,v)
        ok=True
        for a,c in product((i,i+m),(j,j+m)):
            if (a,c)==(0,N):continue # tangent plane exactly equal here
            margin=(lo-base[1])*Q
            for (l,h),(gl,gh),w in zip(corner(a,c),grad,v):
                margin+=min(val*(r-w) for val in (gl,gh) for r in (l,h))
            if margin<=0:ok=False
        if ok:
            bins[k]+=1;return
        for a,c in product((i,i+m//2),(j,j+m//2)):
            prove(a,c,m//2,k+1)
    prove(0,0,N,0)
    assert sum(x*4**(4-i) for i,x in enumerate(bins))==256
    low=F(Z[0],base[1]); up=F(Z[1],base[0])
    floor=lambda x:x.numerator//x.denominator
    scale=10**12
    print('beta',b,'leaf counts by depth',bins,'optimum bounds / 10^12',floor(scale*low),-floor(-scale*up))
    if b==8:
        # J=0.02, n=100 upper bound via exp(-.64) lower Taylor polynomial.
        t=F(-16,25)
        w=sum(t**j/factorial(j) for j in range(20))
        ratio=1/(1+w*(1/up-1))
        assert ratio<F(984421,1000000) and ratio**100<F(208,1000) and ratio**512<F(323,1000000)
        print('beta=8 J=.02 uniform bound per cell',float(ratio),'100 units',float(ratio**100),'512 units',float(ratio**512))
if __name__=='__main__':
    for b in [F(8),F(11,10),F(2),F(4),F(16)]:cert(b)
