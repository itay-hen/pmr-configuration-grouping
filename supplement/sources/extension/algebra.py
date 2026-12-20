"""Exact Pauli-PMR grouping discovery. Bit 0 is site 1. No dependencies.
Term (f,z,s) acts as i^(popcount(f&z)+2*s+2*parity(z&x)) |x xor f>.
Supply the signs of -H off diagonal. Magnitudes may be arbitrary positive constants.
diag is the list of nonconstant Walsh masks of the diagonal after combining like terms.
"""
from dataclasses import dataclass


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
    def visible(self,x):
        return sum(parity(x&v)<<i for i,v in enumerate(self.diag))
    def run(self,x,w):
        e=0
        for i in w:
            a,b,c=self.terms[i];e+=(a&b).bit_count()+2*(c+parity(b&x));x^=a
        return x,e%4
