"""Graph-unrestricted component certificate and class evaluation for signed Pauli PMR."""
from algebra import *
from reader import model_from_h
from collections import defaultdict
def qform(M,S,p):
    return sum((M.g[i]&S&p&((1<<i)-1)).bit_count() for i in bits(p&S))%2
def certificates(M):
    comps=list(components((1<<M.m)-1,M.g,False))
    if M.conflicts:return dict(status='signature conflict',pair=M.conflicts[0])
    rows=transpose(M.f,M.n)+[sum(parity(h&z)<<i for i,z in enumerate(M.z)) for h in M.hidden]+M.g
    B=null(rows,M.m)
    checks=[sum(qform(M,S,p)<<j for j,p in enumerate(B)) for S in comps]
    L=[linear(B,x) for x in null(checks,len(B))]
    ok=all(not parity(c&p) for c in comps for p in L)
    return dict(status='square cure' if ok else 'inconclusive',components=comps,residual=L)
def idx(M,comps,w):
    ids={i:j for j,S in enumerate(comps) for i in bits(S)}
    return tuple(ids[i] for i in w)
def classify(M,cert,x,w,force_pair=False):
    """Class label of a closed walk plus partner when the entire class is a zero pair."""
    assert cert['status']=='square cure' and M.run(x,w)[0]==x
    comps=cert['components'];p=reduce(xor,(1<<i for i in w),0)
    seq=idx(M,comps,w);w=tuple(w)
    if force_pair or any(seq.count(i)%2 for i in set(seq)):
        z=linear(M.z,p)
        for h in M.hidden:
            if parity(h&z):return 'root',(x^h,w)
        for j,S in enumerate(comps):
            inds=[i for i,t in enumerate(seq) if t==j];a=tuple(w[i] for i in inds)
            if parity(M.g[next(bits(S))]&p):
                cyc=[a[i:]+a[:i] for i in range(len(a))]
                r=cyc.index(min(cyc))
                b=cyc[1 if r%2==0 else -1]
            elif qform(M,S,p):b=a[::-1]
            else:continue
            v=list(w)
            for i,h in zip(inds,b):v[i]=h
            return 'word',(x,tuple(v))
        raise AssertionError('invalid certificate')
    # In the stably sorted operator product take the first half of each component.
    mid=x
    for j in set(seq):
        a=[w[i] for i,t in enumerate(seq) if t==j]
        for h in a[:len(a)//2]:mid^=M.f[h]
    return 'square',(x,seq,mid)

def weight(M,cert,x,seq,mid,g):
    """Jump amplitude only, omitting the common DDEF. Real integer g gives exact Gaussian arithmetic."""
    # Propagate Re and Im separately. The state map can be exponential.
    a={x:(1,0)}
    for j,S in enumerate(cert['components']):
        for _ in range(seq.count(j)//2):
            b=defaultdict(lambda:(0,0))
            for y,(u,v) in a.items():
                for i in bits(S):
                    z,k=M.run(y,(i,))
                    r,s=((u,v),(-v,u),(-u,-v),(v,-u))[k]
                    c,d=b[z];b[z]=c+g[i]*r,d+g[i]*s
            a=b
    u,v=a.get(mid,(0,0));return u*u+v*v

if __name__=='__main__':
    from sys import argv
    with open(argv[1]) as f:M,names=model_from_h(f)
    print('ordered generator names',names)
    if len(set(M.f))<M.m:print('duplicate flips, term-resolved interpretation')
    print(certificates(M))
