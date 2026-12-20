"""Direct occupation-history involution for charge cells with rank-one links.
Orbital order is cell-major. A word lists (source orbital, target orbital).
"""
from itertools import accumulate
def bit(x,i):return x>>i&1
def move(x,a,b):
    assert bit(x,a) and not bit(x,b)
    u,v=sorted((a,b))
    s=-1 if (x&((1<<v)-(2<<u))).bit_count()%2 else 1
    return x^(1<<a)^(1<<b),s

def allowed(x,c,i):return bit(x,i)!=c  # c=1 inserts a particle
def triple_reduce(x,seq):
    # Internal set x just before seq[0], type c on positions 0 and 2
    # seq list stores orbital labels only, alternating directions.
    c=int(not bit(x,seq[0]))
    tags=[]
    while len(seq)>2:
        a,b,d=seq[:3]
        if b!=a and b!=d:
            assert a!=d
            z=[d,b,a]+seq[3:]
            for t in reversed(tags):
                h=z[0]
                if allowed(x,c,t):z=[t,t,h]+z[1:]
                else:z=[h,t,t]+z[1:]
            return z
        if b==a:tags.append(b);seq=[d]+seq[3:]
        else:tags.append(b);seq=[a]+seq[3:]
    assert len(seq)==2 and seq[0]==seq[1]
    return None

class Cells:
    def __init__(self,sizes,edges):
        self.sizes=sizes;self.edges=edges
        self.bins=[list(range(i,i+b)) for i,b in zip(accumulate([0]+sizes),sizes)]
        self.where=[j for j,b in enumerate(sizes) for _ in range(b)]
        self.masks=[sum(1<<x for x in a) for a in self.bins]
        self.links=[(a,b) for u,v in edges for a in self.bins[u] for b in self.bins[v]]
    def local(self,x,w):
        for a,b in w:
            x,s=move(x,a,b)
        return x
    def label(self,x,w):
        return tuple((x&m).bit_count() for m in self.masks),tuple((self.where[a],self.where[b]) for a,b in w)
    def partner(self,x,w):
        # First offending cell. Cell charge record alone selects repeated directions.
        w=tuple(w)
        for m in self.masks:
            idx=[];dirs=[];seq=[]
            for j,(a,b) in enumerate(w):
                if bit(m,a):dirs.append(0);seq.append(a);idx.append(j)
                if bit(m,b):dirs.append(1);seq.append(b);idx.append(j)
            if not idx:continue
            # A closed word has balanced directions. A defect at wrap alone is impossible.
            bad=next((i for i in range(len(seq)-1) if dirs[i]==dirs[i+1]),None)
            if bad is not None:
                z=seq[:];z[bad],z[bad+1]=z[bad+1],z[bad]
            else:z=triple_reduce(x,seq)
            if z is None:continue
            v=list(w)
            for j,c,h in zip(idx,dirs,z):
                a,b=w[j];v[j]=(a,h) if c else (h,b)
            return x,tuple(v)
        return x,w
    def closed(self,N,Q):
        def visit(x,y,w,sign):
            if x==y and w:yield x,w,sign
            if len(w)<Q:
                for a,b in self.links:
                    if bit(y,a)==bit(y,b): continue
                    if bit(y,b):a,b=b,a
                    t,z=move(y,a,b)
                    yield from visit(x,t,w+((a,b),),sign*z)
        for x in range(1<<len(self.where)):
            if x.bit_count()==N:yield from visit(x,x,(),1)
