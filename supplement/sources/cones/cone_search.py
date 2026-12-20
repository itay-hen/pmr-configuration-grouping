"""Small exact invariant-cone search. Vertices are sector labels, g[target,source] is a SymPy matrix.
Use integers or exact Gaussian rationals. Each reverse must be the adjoint.
"""
import sympy as s
from collections import deque,defaultdict
from itertools import combinations
def realcoords(T):
    return s.Matrix([u for x in T for u in x.as_real_imag()])
def inner(A,B):return s.expand((A.H*B).trace())
def membership(B,T,budget):
    """Find an exact nonnegative expansion. A missed expansion merely adds a generator."""
    if T.is_zero_matrix:return []
    v=realcoords(T)
    if B:
        for i,b in enumerate(B):
            if b==v:return [(i,s.Integer(1))]
        # Numerical discovery, accepted only with exact nonnegative reconstruction.
        try:
            import numpy as np
            from scipy.optimize import nnls
            coeff,err=nnls(np.asarray(s.Matrix.hstack(*B),dtype=float),np.array(v,dtype=float).ravel())
            sub=np.flatnonzero(coeff>0).tolist()
            if sub:
                A=s.Matrix.hstack(*(B[j] for j in sub))
                a,params=A.gauss_jordan_solve(v)
                if not params.rows and all(x.is_nonnegative for x in a) and A*a==v:
                    return list(zip(sub,a))
        except (ImportError, ValueError, RuntimeError, OverflowError):
            pass
    for i in range(1,min(len(v),len(B))+1):
        for sub in combinations(range(len(B)),i):
            if budget<=0:return None
            budget-=1
            A=s.Matrix.hstack(*(B[j] for j in sub))
            try:
                a,params=A.gauss_jordan_solve(v)
            except ValueError:continue
            if not params.rows and all(x.is_nonnegative for x in a):
                assert A*a==v
                return list(zip(sub,a))
    return None
def validate(g,r,X):
    assert X.rows==next(M.rows for (t,z),M in g.items() if t==r)
    assert all(g[z,t]==M.H for (t,z),M in g.items())
def output(g,r,X,w):
    Y=X
    for t in w:Y=g[t,r]*Y;r=t
    return inner(X,Y)
def test(g,r,X,limit=150,budget=12,reality=False):
    """An empty queue proves success. A failed pair returns the complete rooted word."""
    validate(g,r,X)
    seen=defaultdict(list);coords=defaultdict(list);cert={}
    Q=deque([(r,X,(),None)]);n=0
    while Q:
        t,Y,w,frm=Q.popleft()
        if Y.is_zero_matrix:cert[frm]=[];continue
        for Z,u in seen[t]:
            c=inner(Z,Y)
            if c.is_real is False or (not reality and c.is_nonnegative is False):
                path=(r,)+w+tuple(reversed((r,)+u))[1:]
                assert output(g,r,X,path[1:])==c
                return dict(status='obstruction',word=path,value=c)
            if c.is_real is None or (not reality and c.is_nonnegative is None):
                raise ValueError('undecided sign, use exact data')
        v=realcoords(Y)
        if reality:
            if coords[t] and s.Matrix.hstack(*coords[t],v).rank()==len(coords[t]):continue
        else:
            a=membership(coords[t],Y,budget)
            if a is not None:cert[frm]=a;continue
        if n>=limit:return dict(status='inconclusive',size=n)
        j=len(seen[t]);n+=1;seen[t].append((Y,w));coords[t].append(v);cert[frm]=[(j,s.Integer(1))]
        for (b,a),M in g.items():
            if a==t:Q.append((b,M*Y,w+(b,),(t,j,b)))
    if reality:return dict(status='real',size=n)
    return dict(status='positive',size=n,gens={t:[Y for Y,w in l] for t,l in seen.items()},arcs=cert)
def verify(g,r,X,res):
    validate(g,r,X);G=res['gens'];arcs=res['arcs']
    def check(t,Y,frm):
        v=s.zeros(*Y.shape)
        for k,a in arcs[frm]:
            assert a.is_nonnegative;v+=a*G[t][k]
        assert v==Y
    check(r,X,None)
    for t,C in G.items():
        for i,A in enumerate(C):
            for B in C:assert inner(A,B).is_nonnegative
            for (b,z),M in g.items():
                if t==z:check(b,M*A,(t,i,b))
    return True
if __name__=='__main__':
    from histogram import put
    g={};one=s.eye(1)
    put(g,0,1,[[1],[0]]);put(g,0,2,[[0],[1]]);put(g,1,2,[[1]])
    put(g,3,0,[[2,1],[1,2]]);put(g,4,3,s.eye(2));put(g,0,4,s.eye(2))
    for r in range(5):
        X=s.eye(1 if r in (1,2) else 2)
        z=test(g,r,X)
        print('positive example root',r,z['status'],z['size'])
        assert verify(g,r,X,z)
    for phase in [-1,s.I]:
        g={}
        for a,b,t in [(1,0,1),(2,1,phase),(0,2,1)]:put(g,a,b,[[t]])
        print('triangle phase',phase,test(g,0,one,reality=True),test(g,0,one))
    g={}
    U=s.Matrix([[3,-4],[4,3]])/5
    put(g,0,1,[[1],[0],[1],[0],[1]])
    put(g,0,2,[[1],[0],[1],[0],[-s.Rational(1,2)]])
    put(g,1,3,[[1]]);put(g,2,3,[[1]])
    put(g,4,0,s.diag(U,s.eye(2),s.Rational(1,5)))
    put(g,5,4,s.eye(5));put(g,6,5,s.eye(5));put(g,0,6,s.eye(5))
    print('nonsemialgebraic example',test(g,1,one,limit=40,budget=8))
