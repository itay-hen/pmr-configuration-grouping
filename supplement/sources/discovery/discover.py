"""Exact Pauli-PMR grouping discovery. Bit 0 is site 1. No dependencies.
Term (f,z,s) acts as i^(popcount(f&z)+2*s+2*parity(z&x)) |x xor f>.
Supply the signs of -H off diagonal. Magnitudes may be arbitrary positive constants.
diag is the list of nonconstant Walsh masks of the diagonal after combining like terms.
"""
from dataclasses import dataclass
from math import comb, factorial
from itertools import permutations
from functools import reduce
from operator import xor
def parity(x):return x.bit_count()&1
def bits(x):
    while x:
        v=x&-x;yield v.bit_length()-1;x-=v
def basis(rows):
    r={}
    for v in rows:
        while v:
            i=v.bit_length()-1
            if i not in r:r[i]=v;break
            v^=r[i]
    return [r[i] for i in sorted(r)]
def null(rows,n):
    b=basis(rows);p=set(v.bit_length()-1 for v in b)
    out=[]
    for j in range(n):
        if j in p:continue
        x=1<<j
        for v in b:
            if parity(x&v):x^=1<<(v.bit_length()-1)
        out.append(x)
    return out
def transpose(cols,n):
    return [sum(((x>>i)&1)<<j for j,x in enumerate(cols)) for i in range(n)]
def linear(cols,u):return reduce(xor,(cols[i] for i in bits(u)),0)
def components(S,g,invert):
    while S:
        seen=0; todo=S&-S
        while todo:
            k=todo&-todo;todo-=k;seen|=k
            nei=g[k.bit_length()-1]
            todo|=S&~seen&(~nei if invert else nei)
        yield seen; S&=~seen
def tree(S,g):
    if S.bit_count()<=1:return []
    for join in (False,True):
        part=next(components(S,g,join))
        if part!=S:
            rest=S^part
            return [(join,part,rest)]+tree(part,g)+tree(rest,g)
    # Proper modules in an indecomposable four-path substitution lie in one child.
    def close(a,b):
        C=(1<<a)|(1<<b)
        while True:
            more=0
            for j in bits(C):more|=g[a]^g[j]
            T=C|(more&S)
            if C==T:return C
            C=T
    left=S;groups=[]
    while left:
        u=next(bits(left))
        group=sum(1<<v for v in bits(left) if close(u,v)!=S)
        if not group:raise ValueError("prime")
        groups.append(group);left^=group
    if len(groups)!=4:raise ValueError("prime")
    for P in permutations(groups):
        if all((g[v]&Q)==(Q if abs(i-j)==1 else 0) for i,A in enumerate(P)
               for j,Q in enumerate(P) if i!=j for v in bits(A)):
            return [(2,*P)]+sum((tree(A,g) for A in P),[])
    raise ValueError("prime")
def path_partner(w,parts):
    loc={i:k for k,B in enumerate(parts) for i in bits(B)}
    ix=[i for i,j in enumerate(w) if j in loc]
    labels=[loc[w[i]] for i in ix]
    def rebuild():
        pool=[iter([w[i] for i in ix if loc[w[i]]==k]) for k in range(4)]
        ans=list(w)
        for i,k in zip(ix,labels):ans[i]=next(pool[k])
        return tuple(ans)
    mixed=[]
    for i in range(0,len(ix)-1,2):
        a,b=labels[i:i+2]
        if abs(a-b)==1:
            labels[i],labels[i+1]=b,a;return rebuild()
        if a!=b:mixed.append((i,tuple(sorted((a,b)))))
    for (i,u),(j,v) in zip(mixed[::2],mixed[1::2]):
        if u!=v:
            labels[i:i+2],labels[j:j+2]=labels[j:j+2],labels[i:i+2]
            return rebuild()
    return None
def path_count(counts):
    # Intended for even child sizes after root character projection.
    if any(x%2 for x in counts):return 0
    a,b,c,d=[x//2 for x in counts]; n=a+b+c+d;ans=0
    for i in range(min(a,c)+1):
        for j in range(min(a-i,d)+1):
            for k in range(min(b,d-j)+1):
                t=i+j+k
                ans+=comb(n,2*t)*4**t*comb(t,i)*comb(t-i,j)*(
                    factorial(n-2*t)//(factorial(a-i-j)*factorial(b-k)*factorial(c-i)*factorial(d-j-k)))
    return ans
@dataclass
class Model:
    n:int
    terms:list
    diag:list
    def __post_init__(self):
        self.f=[a for a,b,c in self.terms];self.z=[b for a,b,c in self.terms]
        self.m=len(self.terms)
        assert self.n>0 and all(0<x<1<<self.n for x in self.f)
        assert all(0<=x<1<<self.n for x in self.z+self.diag)
        self.sig=[self.visible(x) for x in self.f]
        self.g=[sum(parity((a&d)^(b&c))<<i for i,(c,d,_) in enumerate(self.terms)) for a,b,_ in self.terms]
        self.hidden=null(self.diag,self.n)
        self.groups={}
        for i,t in enumerate(self.sig):self.groups[t]=self.groups.get(t,0)|(1<<i)
        self.nodes=[]
        self.conflicts=[(i,j) for i,u in enumerate(self.g) for j in bits(u) if i<j and self.sig[i]!=self.sig[j]]
        if self.conflicts:return
        try:
            for S in self.groups.values():self.nodes+=tree(S,self.g)
        except ValueError:
            self.nodes=None
    def visible(self,x):
        return sum(parity(x&v)<<i for i,v in enumerate(self.diag))
    def run(self,x,w):
        e=0
        for i in w:
            a,b,c=self.terms[i];e+=(a&b).bit_count()+2*(c+parity(b&x));x^=a
        return x,e%4
    def discover(self):
        if self.conflicts:
            i,j=self.conflicts[0]
            return dict(status='negative',reason='different signatures',word=(i,j,i,j),root=0)
        if self.nodes is None:return dict(status='outside',reason='unsupported prime quotient')
        rows=transpose(self.f,self.n)
        rows+=[a for join,*parts in self.nodes if join for a in parts]
        W=null(rows,self.m)
        add=[sum(parity(h&z)<<j for j,z in enumerate(self.z)) for h in self.hidden]
        U=null(rows+add,self.m)
        for p in U:
            w=tuple(self.canon([(p>>i)&1 for i in range(self.m)]));z=linear(self.z,p)
            y,e=self.run(0,w)
            assert y==0 and e%2==0
            if z or e:
                x=0 if e else (z&-z)
                assert self.run(x,w)==(x,2)
                return dict(status='negative',reason='visible residual',word=w,root=x)
        # Keep enough hidden translations to enforce equality on anticommuting edges.
        K=basis(self.f[i]^self.f[j] for i,u in enumerate(self.g) for j in bits(u) if i<j)
        def restrict(h):return sum(parity(h&linear(self.z,p))<<i for i,p in enumerate(W))
        seen=basis(restrict(h) for h in K)
        for h in self.hidden:
            t=basis(seen+[restrict(h)])
            if len(t)>len(seen):K.append(h);seen=t
        assert all(self.visible(h)==0 for h in K)
        return dict(status='positive',erase=K,hidden=self.hidden,dimW=len(W),dimU=len(U))
    def partner(self,x,w,K=None):
        # Intended for certified models and closed words.
        if K is None:K=self.hidden
        w=tuple(w); p=reduce(xor,(1<<j for j in w),0)
        assert linear(self.f,p)==0
        z=linear(self.z,p)
        for h in K:
            if parity(h&z):return x^h,w
        for join,*parts in self.nodes:
            if not join:continue
            if join==2:
                out=path_partner(w,parts)
                if out is not None:return x,out
                continue
            L,R=parts
            ix=[i for i,j in enumerate(w) if (L|R)>>j&1]
            for l,r in zip(ix[::2],ix[1::2]):
                if ((L>>w[l])^(L>>w[r]))&1:
                    z=list(w);z[l],z[r]=z[r],z[l];return x,tuple(z)
        return x,w
    def signed_sum(self,x,w,K=None):
        # Gaussian integer (real,imag). Use the full hidden basis or discover() erase list.
        if K is None:K=self.hidden
        assert self.nodes is not None and not self.conflicts
        w=tuple(w);count=[w.count(i) for i in range(self.m)]
        p=sum((t%2)<<i for i,t in enumerate(count))
        if linear(self.f,p) or any(parity(h&linear(self.z,p)) for h in K):return (0,0)
        c=1<<len(K)
        for join,*parts in self.nodes:
            if join==2:
                c*=path_count([sum(count[i] for i in bits(A)) for A in parts])
                continue
            L,R=parts
            a=sum(count[i] for i in bits(L));b=sum(count[i] for i in bits(R))
            if join:
                if (a&b)&1:return (0,0)
                a//=2;b//=2
            c*=comb(a+b,a)
        seq=self.canon(count)
        e=self.run(x,seq)[1]
        return [(c,0),(0,c),(-c,0),(0,-c)][e]
    def canon(self,count):
        # Canonical depth-first order with left children before right children.
        split={sum(parts):parts for _,*parts in self.nodes}
        def canon(S):
            if S in split:
                return sum((canon(a) for a in split[S]),[])
            j=S.bit_length()-1;return [j]*count[j]
        return sum((canon(S) for S in self.groups.values()),[])
