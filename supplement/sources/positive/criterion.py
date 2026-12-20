"""Exact all-filling criterion for charge-projected transfer words.
An entry (a,b,u,v) is c_b^dag(v)c_a(u), together with its adjoint.
One entry per unordered pair. Scalars can be absorbed in v.
"""
import sympy as s
from itertools import combinations
def components(g):
    unseen=set(g)
    while unseen:
        stack=[min(unseen)];out=[]
        while stack:
            a=stack.pop()
            if a in unseen:
                unseen.remove(a);out.append(a);stack.extend(g[a])
        yield sorted(out)
def order(path,g):
    if len(path)==1:return path
    out=[min(i for i in path if len(g[i])==1)]
    while len(out)<len(path):out.append(next(k for k in g[out[-1]] if k not in out))
    return out
def criterion(sizes,links):
    ports=[{} for d in sizes];pairs=set()
    for i,(a,b,u,v) in enumerate(links):
        assert 0<=a<len(sizes) and 0<=b<len(sizes) and a!=b
        key=tuple(sorted((a,b)))
        if key in pairs:raise ValueError('Only one rank-one block per unordered cell pair')
        pairs.add(key)
        for c,w in [(a,u),(b,v)]:
            z=s.Matrix(w)
            if z.shape!=(sizes[c],1) or z.is_zero_matrix:raise ValueError('bad port')
            ports[c][i]=z
    adj={i:set() for i in range(len(links))};local=[]
    for c,P in enumerate(ports):
        g={i:set() for i in P}
        for i,j in combinations(P,2):
            t=s.simplify((P[i].H*P[j])[0])
            if t.is_zero is None:raise ValueError('unknown overlap')
            if not t.is_zero:
                g[i].add(j);g[j].add(i);adj[i].add(j);adj[j].add(i)
        local.append(g)
    for i,j in combinations(adj,2):
        if j in adj[i] and adj[i]&adj[j]:
            return dict(ok=False,reason='triangle',links=[i,j,min(adj[i]&adj[j])])
    for i in adj:
        if len(adj[i])>2:
            return dict(ok=False,reason='claw',links=[i]+sorted(adj[i])[:3])
    for C in components(adj):
        if all(len(adj[i])==2 for i in C):
            return dict(ok=False,reason='cycle',links=C)
    blocks=[]
    for c,g in enumerate(local):
        for C in components(g):
            L=order(C,g);k=len(L)
            V=s.Matrix.hstack(*(ports[c][j] for j in L))
            rank=V.rank()
            outside=[len(adj[i])-len(g[i]) for i in L]
            if k>=2 and rank==k and outside[0] and outside[-1]:
                return dict(ok=False,reason='full rank between two continuing links',cell=c,links=L)
            if k>1 and rank==k and outside[-1]:L=L[::-1]
            blocks.append((c,L,rank))
    return dict(ok=True,blocks=blocks)
if __name__=='__main__':
    import json,sys
    d=json.load(open(sys.argv[1]))
    print(criterion(d['sizes'],d['links']))
