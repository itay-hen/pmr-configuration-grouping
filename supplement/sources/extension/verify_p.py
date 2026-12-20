from fold import *
from itertools import product
from collections import Counter
def test(M,Q,g=None):
    c=certificates(M)
    if not g:g=[1]*M.m
    assert c['status']=='square cure'
    totals=defaultdict(complex);stats=Counter()
    for q in range(1,Q+1):
        for w in product(range(M.m),repeat=q):
            if M.run(0,w)[0]:continue
            for x in range(1<<M.n):
                k,y=classify(M,c,x,w)
                stats[k]+=1
                a=1j**M.run(x,w)[1]
                if k=='square':
                    for i in w:a*=g[i]
                    totals[y]+=a
                else:
                    assert classify(M,c,*y)==(k,(x,w))
                    assert Counter(y[1])==Counter(w)
                    assert M.visible(y[0])==M.visible(x)
                    assert [M.sig[i] for i in y[1]]==[M.sig[i] for i in w]
                    assert a==-1j**M.run(*y)[1]
    for key,t in totals.items():assert t==weight(M,c,*key,g)
    print('terms',M.m,'order',Q,'class types',dict(stats),'squares',len(totals),'residual',c['residual'])
def cycle(n):
    return Model(n,[(1<<i,(1<<(i-1) if i else 0) | (1 if i==n-1 else 0),0) for i in range(n)],[])
if __name__=='__main__':
    test(cycle(5),6,[1,2,3,1,2])
    test(Model(2,[(1,0,0),(2,3,0),(3,0,0)],[3]),7)
    test(Model(3,[(1,2,0),(2,0,0),(4,0,0),(5,0,0)],[3,4]),6)
    test(Model(2,[(1,0,0),(2,1,0),(3,1,0)],[]),7)
    # A three-leaf star with the outside radical relation among three leaves.
    test(Model(3,[(1,0,0),(2,1,0),(4,1,0),(6,1,0)],[]),6)
    print('large cycle',len(certificates(cycle(81))['components']),'components',certificates(cycle(81))['status'])
    # The four-letter relation has Omega p = 1 on the pair,
    # with two other components odd. Rotation negates its words.
    test(Model(3,[(1,0,0),(2,1,0),(4,0,0),(7,2,0)],[3]),6)
