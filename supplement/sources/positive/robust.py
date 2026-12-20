"""Every microscopic root in every cell-local basis, all fillings."""
import sympy as s
from criterion import components
from itertools import combinations
def robust(ds,links):
    P=[[] for _ in ds];g={a:set() for a in range(len(ds))}
    for a,b,u,v in links:
        assert a!=b and b not in g[a]
        g[a].add(b);g[b].add(a)
        for i,x in ((a,u),(b,v)):
            p=s.Matrix(x)
            if p.shape!=(ds[i],1) or p.is_zero_matrix:raise ValueError('bad port')
            P[i].append(p)
    for C in components(g):
        if sum(len(g[a]) for a in C)>2*(len(C)-1):return False
    for V in P:
        for x,y in combinations(V,2):
            if s.simplify((x.H*y)[0])!=0 and s.Matrix.hstack(x,y).rank()!=1:return False
        for x in V:
            if sum(s.simplify((x.H*y)[0])!=0 for y in V)>2:return False
    return True
if __name__=='__main__':
    from verification import star,trace
    from criterion import criterion
    from rays import test
    for u in ([[1,1],[2,1]],[[1,1],[1,-1]],[[1,1],[1,1]],[[1],[1],[1]]):
        ds,L=star(u)
        print(u,criterion(ds,L)['ok'],robust(ds,L))
    # Triangle with orthogonal ends at one cell and scalar elsewhere.
    ds=[2,1,1]
    L=[(0,1,[1,1],[1]),(1,2,[1],[1]),(2,0,[1],[1,-1])]
    print('split triangle',criterion(ds,L)['ok'],robust(ds,L),trace(ds,L,[1,2,3],1))
    assert not robust(ds,L) and criterion(ds,L)['ok']
