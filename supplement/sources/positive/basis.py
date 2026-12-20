"""Construct exact (unnormalized) orthogonal mode columns for successful inputs.
The edge list gives support only. Normalize each column before gauging its phase.
"""
from criterion import criterion,components
import sympy as s
def basis(ds,links):
    cert=criterion(ds,links)
    if not cert['ok']:raise ValueError(cert)
    F=[[] for _ in ds]
    def add_mode(c,v):
        for f in F[c]:
            v=s.simplify(v-f*((f.H*v)[0]/(f.H*f)[0]))
        if not v.is_zero_matrix:F[c].append(v)
    inp={}
    for i,(a,b,u,v) in enumerate(links):
        inp[a,i]=s.Matrix(u);inp[b,i]=s.Matrix(v)
    for c,L,rank in cert['blocks']:
        start=len(F[c])
        for i in L:add_mode(c,inp[c,i])
        assert len(F[c])==start+rank
    for c,d in enumerate(ds):
        for j in range(d):add_mode(c,s.eye(d)[:,j])
        assert len(F[c])==d
    g={(c,j):set() for c,d in enumerate(ds) for j in range(d)}
    support=[]
    for i,(a,b,u,v) in enumerate(links):
        def active(c):return [(c,j) for j,f in enumerate(F[c]) if s.simplify((f.H*inp[c,i])[0])!=0]
        for p in active(a):
            for q in active(b):
                g[p].add(q);g[q].add(p)
                support.append((p,q))
    assert all(len(g[p])<=2 for p in g)
    assert all(any(len(g[p])<2 for p in C) for C in components(g))
    return F,support
if __name__=='__main__':
    from verification import full,star
    for ds,L in [star([[1,1],[2,1]]),star([[1,s.I,0],[1,0,1],[0,0,1]])]+[full(k,True) for k in range(2,9)]:
        F,E=basis(ds,L)
        print(ds,'modes',sum(map(len,F)),'support edges',len(E))
