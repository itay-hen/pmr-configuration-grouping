"""Run with OPENBLAS_NUM_THREADS=1 python3 checks.py. NumPy and SymPy."""
from itertools import product
from functools import reduce
import numpy as np
import sympy as sp
from math import factorial
from collections import defaultdict
assert __debug__
I=np.eye(2,dtype=int); X=I[::-1]; Z=np.diag([1,-1]);Y=1j*X@Z
def kron(*a):return reduce(np.kron,a)
x,b,c=[kron(*(X if i==j else I for j in range(3))) for i in range(3)]
z,d,e=[kron(*(Z if i==j else I for j in range(3))) for i in range(3)]
E=np.eye(8,dtype=int)
P=z@e; S=(E+P)//2
# Energy units 1/20. kappa=1/4 and C=6.
H=(4*E+27*z+33*e)@d+10*z+6*e-20*P+60*(x+kron(Y,Y,I).real.astype(int))+20*c
A=120*E-H-10*S
D=np.eye(64,dtype=int)
F=kron(H,E)+kron(E,H)-5*kron(P,P)
B=[kron(A,E),kron(E,A),20*kron(S,S)]
assert np.array_equal(sum(B),235*D-F)
def powertraces():
    # Test individual words by independent product in 64 states, integer arithmetic.
    local=[E,A,S]
    n=0
    def step(q,U,V,M):
        nonlocal n
        n+=1
        w=int(np.trace(U))*int(np.trace(V))
        assert w>=0 and w==np.trace(M)
        if q<6:
            for T,(L,R) in zip(B,[(A,E),(E,A),(20*S,S)]):
                step(q+1,L@U,R@V,(T@M))
    # Bound intermediate int64 sizes by induced norm.
    assert 64*max(abs(K).sum(1).max().item() for K in B)**6<2**63
    step(0,E,E,D)
    print('spin words checked through order 6:',n)
    # Sum ALL orders by gaps between bond events. q up to 10.
    # At fixed locations of the m bonds, local slots in each gap interleave
    # with binomial multiplicity. Instead aggregate the 3^q words recursively
    # by their cyclic list of powers between projectors on each site.
    def inc(t):return t[:-1]+(t[-1]+1,)
    f={((0,),(0,)):1}
    W=np.eye(64,dtype=object);M=sum(B).astype(object)
    from functools import lru_cache
    @lru_cache(None)
    def tr(t):
        a=E.astype(object)
        for i,s in enumerate(t):
            if i:a=S@a
            a=np.linalg.matrix_power(A.astype(object),s)@a
        return int(a.trace())
    for q in range(11):
        total=0
        g=defaultdict(int)
        for (u,v),k in f.items():
            val=tr(u)*tr(v)*20**(len(u)-1)
            assert val>=0
            total+=val*k
            g[inc(u),v]+=k;g[u,inc(v)]+=k;g[u+(0,),v+(0,)]+=k
        assert total==W.trace() and sum(f.values())==3**q
        W=M@W;f=g
    print('integer coefficient sums through order 10:',(3**11-1)//2,'words')
    # Independent spectrum and a positive bond-only continuous time quadrature
    # for the first two nontrivial integrated coefficients.
    from numpy.polynomial.legendre import leggauss
    h=(H+10*S)/20
    vals,Q=np.linalg.eigh(h)
    def tr_pair(t,beta):
        C=Q.T@S@Q
        return np.exp(-t*vals)@(C**2)@np.exp(-(beta-t)*vals)
    for beta in [0.5,2.]:
        r,w=leggauss(64)
        q2=beta**2/4*sum(ww*tr_pair((rr+1)*beta/2,beta)**2 for rr,ww in zip(r,w))
        # divided differences for the full two-cell bond insertion
        ee=(vals[:,None]+vals[None,:]).ravel()
        T=kron(Q.T@S@Q,Q.T@S@Q)
        a,b=ee[:,None],ee[None,:]
        diff=np.exp(-beta*a)-np.exp(-beta*b)
        den=b-a
        expdd=np.divide(diff,den,out=beta*np.exp(-beta*(a+b)/2),where=abs(den)>1e-10)
        q2ref=beta/2*np.sum(T**2*expdd)
        assert abs(q2/q2ref-1)<1e-11
        zz=np.exp(-beta*np.linalg.eigvalsh(F/20)).sum()
        print('beta',beta,'Z',zz,'bond quadratic coefficient relative error',abs(q2/q2ref-1))
def kernel():
    M=(Z+X)/np.sqrt(2);N=(Z-X)/np.sqrt(2)
    count=0
    for axis,limit in [(N,np.sqrt(2)-1),(-M,1)]:
        for r in np.linspace(0,limit,13):
            for u,v in [(1,1),(1.3,1.3),(2.2,1.1)]:
                L=(u*I+M)/(1+u)
                R=(v*I+r*axis)/(1+u)
                power=I.copy()
                K=I.copy()
                for n in range(1,151):
                    power=power@L
                    K=R@K+power
                    assert K.min()>-2e-13
                    count+=1
    print('scaled pair matrices checked',count)
    # Witness outside the regime
    for axis,r in [(N,.5),(-M,1.1)]:
        L=(I+M)/2;R=(I+r*axis)/2;K=I.copy()
        for n in range(1,50):
            K=R@K+L
            if K.min()<-1e-9:
                print('outside threshold',r,'first failing order',n,'minimum',K.min())
                break
        else:raise AssertionError
def fock(L,i,j,t,V):
    # Direct matrix in the occupation basis. Use unscaled integer t,V with
    # 4 V times the shifted bond to avoid fractions.
    R=np.zeros((1<<L,1<<L),dtype=object)
    for x in range(1<<L):
        a=x>>i&1;b=x>>j&1
        R[x,x]=4*t*t-V*V*(1-2*a)*(1-2*b)
        if a!=b:
            sign=(-1)**sum(x>>k&1 for k in range(min(i,j)+1,max(i,j)))
            R[x^(1<<i)^(1<<j),x]=sign*4*t*V
    return R
def detweight(L,word,t,V):
    # 4V B = (2t+V X)(2t+V Y), represented by one real skew determinant
    q=len(word);K=sp.zeros(2*q);R=sp.eye(2*q)
    last={}
    for a,(i,j) in enumerate(word):
        K[2*a,2*a+1]=2*t
        for h,site in enumerate((i,j)):
            p=2*a+h
            if site in last:R[p,last[site]]=-1
            last[site]=p
            for b in range(a):
                if word[b][h]==site:K[2*b+h,p]=(1 if h else -1)*V
    K=K-K.T
    sparse=R*K*R.T
    assert max([sum(x!=0 for x in sparse.row(i)) for i in range(2*q)]+[0])<=6
    return 2**L*int(sparse.det(method='domain-ge'))
def fermion():
    count=0
    edges=[(0,1),(2,1),(2,3),(0,3)]
    for t,V in [(1,1),(1,2),(1,3)]:
        B={ij:fock(4,*ij,t,V) for ij in edges}
        for q in range(5):
            for w in product(edges,repeat=q):
                U=np.eye(16,dtype=object)
                for ij in w:U=U@B[ij]
                val=detweight(4,w,t,V)
                assert val==U.trace() and val>=0,(V,w,val,U.trace())
                count+=1
    print('integer Fock vs skew determinant words checked',count)
    for L in (4,8,12,16,32):
        w=[(i,i+1) for i in range(0,L,2)]+[((i+1)%L,i) for i in range(1,L,2)]
        for V in [1,2,3]:
            a=detweight(L,w,1,V)
            assert a==(4*V)**L*((sp.Rational(2,V))**(L//2)-sp.Rational(V,2)**(L//2))**2
            if L<=8:
                U=np.eye(1<<L,dtype=np.int64)
                for e in w:U=U@fock(L,*e,1,V).astype(np.int64)
                assert int(U.trace())==a
        print('cycle closed formula verified, L=',L)
if __name__=='__main__':
    powertraces();kernel();fermion()

def star():
    # Local constants in the optional high-temperature bound, t=1, V=2
    h=-sum(fock(4,0,i,1,2).astype(float)/8-.5*np.eye(16) for i in (1,2,3))
    ab=-abs(h);np.fill_diagonal(ab,np.diag(h))
    for beta in (.1,.25,.5,1):
        r=sum(np.exp(-beta*np.linalg.eigvalsh(h)))/sum(np.exp(-beta*np.linalg.eigvalsh(ab)))
        print('isolated star beta, ratio',beta,r)
        assert 0<r<1
if __name__=='__main__':star()

def refined_check():
    # Keep only the visible cycle at a site while summing microscopic paths.
    # Group by distinct cyclic rotations, including static records.
    ix=[[0,2],[1,3],[4,6],[5,7]]
    def sums(w):
        def key(seq):
            a=tuple(y for x,y in zip(seq,seq[1:]) if x!=y)
            return min(a[i:]+a[:i] for i in range(len(a))) if a else (seq[0],)
        out=defaultdict(int)
        def visit(seq,R):
            i=len(seq)-1
            if i==len(w):
                if seq[0]==seq[-1]:out[key(seq)]+=int(R.trace())
                return
            u=seq[-1]
            for v in range(4):
                if i+1==len(w) and v!=seq[0]:continue
                M=(S if w[i] else A)[np.ix_(ix[v],ix[u])]
                if M.any():visit(seq+[v],M@R)
        for root in range(4):visit([root],I)
        return out
    counts=0
    for m in range(7):
        for w in product(range(2),repeat=m):
            vals=sums(w)
            T=E
            for j in w:T=(S if j else A)@T
            assert sum(vals.values())==int(T.trace()) and min(vals.values())>=0
            counts+=len(vals)
    print('local word and cycle classes checked through order six',counts)
if __name__=='__main__':refined_check()
