"""Graph 3-colorability to fixed-root Pauli histogram negativity. Integer check of gadgets."""
from discover import Model,linear,bits,null,transpose
from itertools import combinations,product
def reduce_graph(n,edges):
    assert n>=1
    v=lambda i,c:3*i+c+1
    forbidden=[(v(i,c),v(i,d)) for i in range(n) for c,d in combinations(range(3),2)]
    forbidden+=[(v(i,c),v(j,c)) for i,j in edges for c in range(3)]
    groups=[[] for _ in range(3*n+1)]
    def new(a):
        j=sum(map(len,groups));groups[a].append(j);return j
    wires=[[new(0)]+[new(v(i,c)) for c in range(3)] for i in range(n)]
    pairs=[(new(i),new(i),new(j),new(j)) for i,j in forbidden]
    for g in groups:
        while len(g)<3:new(groups.index(g))
    m=sum(map(len,groups));f=[0]*m;z=[0]*m;k=0; eq={}
    def row(g):
        nonlocal k
        for j in g:f[j]|=1<<k
        k+=1
    for g in groups:
        for i,j in zip(g,g[1:]+g[:1]):eq[i,j]=1<<k;row([i,j])
    for g in wires:row(g)
    for a,aa,b,bb in pairs:
        z[b]=eq[a,aa];z[aa]=eq[b,bb]
    M=Model(k,[(f[i],z[i],int(i==groups[0][0])) for i in range(m)],[])
    assert len(set(f))==m and max((x|y).bit_count() for x,y in zip(f,z))<=3
    assert all(not x&y for x,y in zip(f,z))
    assert {tuple(sorted((i,j))) for i,h in enumerate(M.g) for j in bits(h)}=={p for a,aa,b,bb in pairs for p in [(a,b),(aa,bb)]}
    return M,groups
if __name__=='__main__':
    for n in range(1,5):
        e=list(combinations(range(n),2));tested=0
        for u in range(1<<len(e)):
            edges=[e[i] for i in bits(u)]
            M,g=reduce_graph(n,edges)
            B=null(transpose(M.f,M.n),M.m)
            assert len(B)==2*n+1
            count=0
            for a in range(1,1<<len(B)):
                p=linear(B,a)
                if any(M.g[i]&p for i in bits(p)):continue
                assert M.run(0,tuple(bits(p)))==(0,2)
                count+=1
            expected=sum(all(x[i]!=x[j] for i,j in edges) for x in product(range(3),repeat=n))
            assert count==expected
            assert M.discover()['status']=='positive'
            tested+=1
        print(n,'vertices',tested,'graphs verified')
