from random import Random
from criterion import criterion
from rays import test
from verification import trace
from itertools import combinations
from collections import Counter
def run(num):
    rng=Random(522)
    count=Counter()
    for i in range(num):
        ds=[1]*rng.choice([3,4,5])
        for j in rng.sample(range(len(ds)),rng.randrange(min(2,6-len(ds))+1)):ds[j]=2
        def vec(d):
            return [1] if d==1 else rng.choice([[1,0],[0,1],[1,1],[1,-1],[2,1]])
        L=[(a,b,vec(ds[a]),vec(ds[b])) for a,b in combinations(range(len(ds)),2) if rng.random()<.56]
        alg=criterion(ds,L)
        ok=True
        for n in range(1,sum(ds)):
            out=test(ds,L,n)
            if not out['ok']:
                ok=False
                roots=trace(ds,L,out['word'],n)[1]
                def charge(x):
                    return tuple(sum(sum(ds[:i])<=j<sum(ds[:i+1]) for j in x) for i in range(len(ds)))
                assert sum(v for x,v in roots.items() if charge(x)==out['root'])==out['value']
                break
        assert alg['ok']==ok,(ds,L,out,alg)
        count[alg.get('reason','pass')]+=1
        if (i+1)%25==0:print(i+1,dict(count),flush=True)
if __name__=='__main__':run(100)
