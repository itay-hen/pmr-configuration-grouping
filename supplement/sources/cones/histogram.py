"""Exact PMR histogram and transfer-word amplitudes. Rows are targets. SymPy."""
import sympy as s
from itertools import product
def put(g,i,j,T):
    T=s.Matrix(T);g[i,j]=T;g[j,i]=T.H
def jump(g,w):
    assert w[0]==w[-1] and len(w)>1
    A=s.eye(g[w[0],w[1]].rows)
    for i,j in zip(w,w[1:]):A=g[j,i]*A
    return s.expand(A.trace())
def history(g,r,h):
    """Cyclic counts h exclude the repeated final root, q=sum(h)>0."""
    assert h[r]>0
    q=sum(h);n=len(h)
    I=s.eye(next(v.rows for (i,j),v in g.items() if i==r))
    level={(r,tuple([0]*n)):I}
    for k in range(q):
        nxt={}
        for (i,c),A in level.items():
            if c[i]>=h[i]:continue
            d=c[:i]+(c[i]+1,)+c[i+1:]
            for j in range(n):
                if (j,i) not in g:continue
                B=g[j,i]*A
                if (j,d) in nxt:nxt[j,d]+=B
                else:nxt[j,d]=B
        level=nxt
    return s.expand(level.get((r,tuple(h)),s.zeros(I.rows)).trace())
def bmv(X,Y,p,q):
    A=X.H*X;B=Y.H*Y
    level=[s.eye(A.rows)]
    for t in range(1,p+q+1):
        level=[(A*level[i] if i<t else s.zeros(A.rows))+(B*level[i-1] if i else s.zeros(A.rows)) for i in range(t+1)]
    return level[q].trace()
def check():
    X=s.Matrix([[5,0,0],[0,1,0]])
    Y=s.Matrix([[-1,4,-12],[0,-6,-30]])
    g={};put(g,1,0,X);put(g,2,0,Y)
    w=lambda a:[0]+[x for i in a for x in (i,0)]
    terms=[jump(g,w(a)) for a in product([1,2],repeat=6) if sum(a)==9]
    print('XXYYXY',jump(g,w([1,1,2,2,1,2])),'negative',sum(int(t<0) if isinstance(t,int) else (1 if t<0 else 0) for t in terms),'of',len(terms),'histogram',sum(terms))
    assert sum(terms)==bmv(X,Y,3,3)==history(g,0,[6,3,3])
    for m in range(1,13):
        for p in range(m+1):
            h=[m,p,m-p];T=bmv(X,Y,p,m-p)
            assert T>=0
            for r in range(3):
                if h[r]:assert history(g,r,h)*m==T*h[r]
    print('all 90 visit-count pairs through order 24 passed for each eligible root level')
    g={};put(g,0,1,[[1,0]]);put(g,1,2,[[-1,4],[4,4]]);put(g,3,2,[[1,0]])
    v=[jump(g,w) for w in [[0,1,2,3,2,1,2,1,0],[0,1,2,1,2,3,2,1,0]]]
    print('four-level path',v,history(g,0,[1,3,3,1]))
    assert sum(v)==history(g,0,[1,3,3,1])==-62
    g={}
    for i,u in enumerate([[1,0],[1,1],[1,-2]],1):put(g,i,0,[u])
    assert history(g,0,[3,1,1,1])==-6
    print('three leaf star',history(g,0,[3,1,1,1]))
    for l in range(3,9):
        g={}
        for i in range(l):put(g,i,(i+1)%l,[[1 if i else -1]])
        assert history(g,0,[1]*l)==-2
    print('cycles 3 to 8 give -2')
if __name__=='__main__':check()
