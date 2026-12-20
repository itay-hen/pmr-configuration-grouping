from discover import *
from itertools import product,permutations,combinations
from collections import Counter,defaultdict
from random import Random
def cosets(K):
    S={0}
    for h in K:S|={x^h for x in S}
    return S
def exhaustive(M,limit,show=False):
    result=M.discover()
    K=result['erase'];assert result['status']=='positive'
    H=cosets(K);out=Counter();net=defaultdict(complex)
    for q in range(limit+1):
        for w in product(range(M.m),repeat=q):
            if M.run(0,w)[0]:continue
            rec=tuple(M.sig[i] for i in w),tuple(w.count(i) for i in range(M.m))
            for x in range(1<<M.n):
                key=(min(x^h for h in H),rec)
                a=M.run(x,w)[1]; net[key]+=1j**a
                y,u=M.partner(x,w,K)
                out['walks']+=1
                assert M.partner(y,u,K)==(x,w)
                assert x^y in H and Counter(w)==Counter(u) and rec[0]==tuple(M.sig[i] for i in u)
                assert M.run(y,u)[0]==y
                if (x,w)==(y,u):
                    assert a==0;out['singletons']+=1
                else:
                    out['root' if x!=y else 'shuffle']+=1
                    assert (M.run(y,u)[1]-a)%4==2
                if a==2:out['raw-negative']+=1
    for (x,(sig,c)),value in net.items():
        u=[i for i,cnt in enumerate(c) for j in range(cnt)]
        assert value==complex(*M.signed_sum(x,u,K)) and value.imag==0 and value.real>=0
        out['classes']+=1
        if value==0:out['zero-classes']+=1
    print('limit',limit,result,dict(out))
def random_test():
    rng=Random(314)
    count=Counter()
    for rep in range(1200):
        n=rng.choice([3,4]);m=rng.randint(3,5)
        f=rng.sample(range(1,1<<n),m)
        terms=[(v,rng.randrange(1<<n),rng.randrange(2)) for v in f]
        diag=[] if rep%3 else [rng.randrange(1,1<<n)]
        M=Model(n,terms,diag); result=M.discover()
        if result['status']=='outside':count['outside']+=1;continue
        if M.conflicts:
            count['cross']+=1
            assert M.run(0,result['word'])==(0,2)
            continue
        # Verify the full hidden-root criterion by summing square-free orders directly.
        sols=null(transpose(M.f,n),m); H=cosets(M.hidden); negative=False
        for p in cosets(sols):
            letters=list(bits(p))
            for x in range(1<<n):
                words=[w for w in permutations(letters) if [M.sig[i] for i in w]==[M.sig[i] for i in letters]]
                y=sum(1j**M.run(x^h,w)[1] for h in H for w in words)
                assert y==complex(*M.signed_sum(x,letters))
                negative|=y.imag!=0 or y.real<0
                if result['status']=='positive':
                    for w in words:
                        u,v=M.partner(x,w,result['erase'])
                        assert M.partner(u,v,result['erase'])==(x,w)
                        if (u,v)==(x,w):assert M.run(x,w)[1]==0
                        else:assert (M.run(u,v)[1]-M.run(x,w)[1])%4==2
        assert negative==(result['status']=='negative'),(rep,M,sols,result,M.g,M.nodes)
        count[result['status']]+=1
    print('random classification',dict(count))
def cells(N):
    t=[];d=[]
    for j in range(N):
        a,b,c=1<<(3*j),2<<(3*j),4<<(3*j)
        t.extend([(a,b,0),(b,0,0),(c,0,0),(a|c,0,0)])
        d.extend([a|b,c])
        if j:d.append(c|(c>>3))
    return Model(3*N,t,d)
def graph_model(n,edges):
    return Model(n,[(1<<i,sum(1<<j for j in range(i) if (j,i) in edges),0) for i in range(n)],[])
if __name__=='__main__':
    exhaustive(cells(1),8)
    exhaustive(graph_model(4,[(0,1),(0,2),(0,3),(1,2)]),6)
    # A 4-cycle, with surviving dependent parity 1111, requires the central sign test.
    t=[(1,0,0),(2,0,0),(4,3,0),(7,3,1)]
    exhaustive(Model(3,t,[]),6)
    t[-1]=(7,3,0)
    assert Model(3,t,[]).discover()['status']=='negative'
    exhaustive(graph_model(4,[(0,1),(1,2),(2,3)]),8)
    exhaustive(graph_model(5,[(0,1),(1,2),(2,3),(1,4),(0,4),(2,4)]),6)
    random_test()
    m=cells(40);s=m.discover()
    print('size',m.n,'qubits',m.m,'terms',s['status'],'translations',len(s['erase']))
