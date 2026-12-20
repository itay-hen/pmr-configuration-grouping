"""Read H directly as one real coefficient and one Pauli string per line.
On the command line the first symbol is site 1, corresponding to the low bit internally.
"""
from algebra import Model,bits
from collections import defaultdict
from fractions import Fraction
from argparse import ArgumentParser

def model_from_h(lines):
    d=defaultdict(Fraction); n=None
    for line in lines:
        line=line.partition('#')[0].strip()
        if not line:continue
        number,term=line.split()
        if n is None:n=len(term)
        if not len(term)==n or set(term)-set('IXYZ'):raise ValueError(line)
        d[term]+=Fraction(number)
    if not n:raise ValueError('empty Hamiltonian')
    jumps=[];masks=[];names=[]
    for term,coeff in d.items():
        if not coeff:continue
        x=sum(1<<i for i,t in enumerate(term) if t in 'XY')
        z=sum(1<<i for i,t in enumerate(term) if t in 'YZ')
        if x:
            jumps.append((x,z,int(coeff>0))) # off-diagonal coefficient in -H
            names.append(term)
        elif z:masks.append(z)
    return Model(n,jumps,masks),names

