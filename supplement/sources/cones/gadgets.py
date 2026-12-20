"""Finite exact checks for reversible transfer gadgets. No undecidability oracle."""
import sympy as s
from itertools import product
from histogram import put,jump
from math import lcm
R=s.Rational
X=s.Matrix([[5,0,0],[0,3,-4],[0,4,3]])/5
Z=s.Matrix([[3,-4,0],[4,3,0],[0,0,5]])/5
p=s.Matrix([1,1,0])
P=p.col_join(p)
def den(A):return lcm(*(int(t.q) for t in A))
def gadget(U,H):
    # vertices 0=hub, 1=x, 2=y, 3=bridge. Each generator uses one four-cycle.
    v=P;c=s.Matrix([2,0])
    a=v.col_join(c).col_join(s.Matrix([1]))
    eps=R(1,2*den(H));D=lcm(*(den(u) for u in U))
    b=(-H*v).col_join(c).col_join(s.Matrix([-eps]))
    A=[s.diag(u,s.eye(2),R(1,D)) for u in U]
    g={};put(g,0,1,a);put(g,0,2,b);put(g,1,3,[[1]]);put(g,2,3,[[1]])
    for i,M in enumerate(A):
        j=4+3*i
        put(g,j,0,M);put(g,j+1,j,s.eye(9));put(g,j+2,j+1,s.eye(9));put(g,0,j+2,s.eye(9))
    return g,A,a,b
def check():
    mats=[X,X.T,Z,Z.T]
    mod=lambda M:M.applyfunc(lambda t:t%5)
    for i,M in enumerate(mats):
        assert M.T*M==s.eye(3)
        assert mod(5*M*p)!=s.zeros(3,1) and mod(5*M).det()%5==0
        assert all(x%5==0 for x in (5*M).adjugate())
        for j,L in enumerate(mats):assert (mod(25*M*L)==s.zeros(3))==(j==i^1)
    print('four generator residues, all sixteen ordered products and test vector passed')
    U=[s.diag(X,Z),s.diag(Z,X)]
    for H in [U[1]*U[0],s.diag(X,s.eye(3))]:
        g,A,a,b=gadget(U,H)
        G=[*U,*(u.T for u in U)]
        T=[*A,*(u.T for u in A)]
        total=negative=0
        def visit(V,B,k):
            nonlocal total,negative
            total+=1
            assert B.trace()>=0 and a.dot(B*a)>=0 and b.dot(B*b)>=0
            score=b.dot(B*a)
            assert (score<0)==(V==H)
            assert (a.dot(B*b)<0)==(V.T==H)
            if score<0:negative+=1
            if k:
                for u,t in zip(G,T):visit(u*V,t*B,k-1)
        visit(s.eye(6),s.eye(9),5)
        print('core words tested',total,'matching',negative)
        if H==U[1]*U[0]:
            w=[1,0,4,5,6,0,7,8,9,0,2,3,1]
            assert jump(g,w)==-R(1,1250)
            print('full negative walk',w,'trace',jump(g,w))
        # Enumerate all starting vertices and all walks of length up to 8 with immediate reversals allowed.
        count=0
        def back(r,i,B,k,q):
            nonlocal count
            if i==r and q:
                count+=1;assert B.trace()>=0
            if k:
                for (j,z),D in g.items():
                    if z==i:back(r,j,D*B,k-1,q+1)
        for r in sorted({i for i,j in g}):
            d=next(x.rows for (i,j),x in g.items() if i==r)
            back(r,r,s.eye(d),8,0)
        print('full closed walks up to 8',count)
if __name__=='__main__':check()
