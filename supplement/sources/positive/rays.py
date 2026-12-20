"""Exact fixed-root and charge tests via propagated rays. SymPy, small systems only."""
from collections import deque
from itertools import combinations
import sympy as s
def fock(ds,links,n):
    off=[sum(ds[:i]) for i in range(len(ds))]
    basis={}
    for sites in combinations(range(sum(ds)),n):
        r=tuple(sum(j<=i<j+d for i in sites) for j,d in zip(off,ds))
        basis.setdefault(r,[]).append(sites)
    edges={r:{} for r in basis}
    for j,(a,b,u,v) in enumerate(links,1):
        for r,X in basis.items():
            if not r[a] or r[b]==ds[b]:continue
            t=list(r);t[a]-=1;t[b]+=1;t=tuple(t)
            Y=basis[t]
            T=s.zeros(len(Y),len(X))
            for l,x in enumerate(X):
                for i,z in enumerate(u,off[a]):
                    if i not in x or z==0:continue
                    for k,h in enumerate(v,off[b]):
                        if k in x or h==0:continue
                        y=tuple(sorted(set(x)-{i}|{k}))
                        T[Y.index(y),l]=(-1)**(x.index(i)+y.index(k))*s.conjugate(z)*h
            edges[r][j]=(t,T)
            edges[t][-j]=(r,T.H)
    return basis,edges
def same_positive_ray(v,w):
    # Used only after equality of projective keys, never for zero vectors.
    return positive(inner(v,w))
def positive(c):
    c=s.simplify(c)
    if c.is_real is False:return False
    if c.is_nonnegative is None:raise ValueError('undecided sign')
    return bool(c.is_nonnegative)
def inner(X,Y):
    return s.expand((X.H*Y).trace())
def orbit(edges,r,X,limit=None):
    seen={t:{} for t in edges};q=deque([(r,X,())])
    size=0
    while q:
        t,T,w=q.popleft()
        a=next((z for z in T if z!=0),None)
        if a is None:continue
        key=tuple(s.cancel(z/a) for z in T)
        for U,v in seen[t].values():
            c=inner(U,T)
            if not positive(c):
                return False,w+tuple(-i for i in reversed(v)),c
        if key in seen[t]:continue
        if limit and size>=limit:return None,size,None
        seen[t][key]=(T,w);size+=1
        for j,(h,B) in edges[t].items():q.append((h,B*T,w+(j,)))
    return True,size,None
def test(ds,links,n,fixed=False,limit=None):
    if max(ds)>2 and limit is None:raise ValueError('use a ray limit for unbounded local dimensions')
    basis,edges=fock(ds,links,n);total=0;unfinished=False
    for r,X in basis.items():
        E=s.eye(len(X))
        for i in range(len(X) if fixed else 1):
            ok,w,c=orbit(edges,r,E[:,i] if fixed else E,limit)
            if ok is False:return dict(ok=False,root=X[i] if fixed else r,word=w,value=c)
            if ok is None:unfinished=True
            total+=w
    return dict(ok=None if unfinished else True,rays=total)
if __name__=='__main__':
    from verification import star,full
    for model in [star([[1,1],[2,1]]),full(2),([1]*4,[(i,(i+1)%4,[1],[1]) for i in range(4)])]:
        for n in range(1,sum(model[0])//2+1):
            for flag in (False,True):
                print(model[0],n,'fixed' if flag else 'charge',test(*model,n,flag),flush=True)
