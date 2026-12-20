"""Square-free nonnegativity can fail to extend to all multiplicities."""
from fold import *
from itertools import permutations,combinations
from functools import lru_cache
# 0=I,1=Z mask data. First five independent flips, the sixth closes 0135.
edges=[(0,2),(0,3),(0,5),(1,3),(1,4),(1,5),(2,3),(2,4),(4,5)]
t=[(1<<i,sum(1<<j for j in range(i) if (j,i) in edges),0) for i in range(5)]
f=t[0][0]^t[1][0]^t[3][0]
z=t[0][1]^t[1][1]^t[3][1]
t.append((f,z,1))
M=Model(5,t,[31])
def label(i):
    f,z,s=M.terms[i]
    return ''.join('IXZY'[int(bool(f&(1<<j)))+2*int(bool(z&(1<<j)))] for j in range(M.n))
if __name__=='__main__':
    assert [(i,j) for i,j in combinations(range(6),2) if M.g[i]>>j&1]==edges
    assert all(M.run(x,(0,1,3,5))==(x,0) for x in range(32))
    print(t,certificates(M))
    print('Hamiltonian H, first character is qubit 1')
    for i in range(6):print(1 if t[i][-1] else -1,label(i))
    for a in [(1,1,0,1,0,1),(1,1,2,1,2,1)]:
        w=sum(([i]*k for i,k in enumerate(a)),[])
        vals=[M.run(0,s)[1] for s in set(permutations(w))]
        print(a,len(vals),'positive',vals.count(0),'negative',vals.count(2),'net',vals.count(0)-vals.count(2))
        assert vals.count(0)-vals.count(2)==(8 if len(w)==4 else -32)
    @lru_cache(None)
    def signed(a):
        if not any(a):return 1
        return sum((-1)**sum(a[j] for j in range(i+1,6) if M.g[i]>>j&1)*signed(a[:i]+(r-1,)+a[i+1:]) for i,r in enumerate(a) if r)
    from itertools import product
    for k in range(1,9):
        a=[p for p in product(range(k+1),repeat=6) if sum(p)==k and not linear(M.f,sum((q%2)<<i for i,q in enumerate(p)))]
        if a:print('order',k,'closed histograms',len(a),'negative',sum(signed(p)<0 for p in a),'min',min(map(signed,a)))
