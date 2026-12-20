"""Independent second test, dropping individual term counts. Rational arithmetic."""
from collections import defaultdict
from fractions import Fraction
from discover import basis
from pauli import model_from_h
import sys
def multiply(A,B):
    # coefficients of real X^f Z^z, represented as real and imaginary Fractions.
    ret=defaultdict(lambda: (Fraction(),Fraction()))
    for (f,z),(a,b) in A.items():
        for (g,t),(c,d) in B.items():
            sign=(-1)**((z&g).bit_count()&1)
            key=(f^g,z^t)
            u,v=ret[key]
            ret[key]=(u+sign*(a*c-b*d),v+sign*(a*d+b*c))
    return {k:v for k,v in ret.items() if v!=(0,0)}
def packet_test(lines):
    M,names=model_from_h(lines)
    coeff=defaultdict(Fraction)
    for line in lines:
        parts=line.partition('#')[0].split()
        if parts:coeff[parts[1]]-=Fraction(parts[0])
    if len(basis(M.groups))!=len(M.groups):
        return 'inconclusive: signatures dependent or zero'
    blocks={}
    for a in M.groups:
        B={}
        for i,(f,z,s) in enumerate(M.terms):
            if M.sig[i]!=a:continue
            e=(f&z).bit_count()%4
            u=coeff[names[i]]*((-1)**(e//2))
            B[f,z]=(Fraction(),u) if e%2 else (u,Fraction())
        for A in blocks.values():
            if multiply(A,B)!=multiply(B,A):return 'inconclusive: noncommuting packets'
        blocks[a]=B
    squares={a:multiply(A,A) for a,A in blocks.items()}
    if any(f!=0 for S in squares.values() for f,z in S):
        return 'positive by squared norm; evaluation cost unresolved'
    return 'positive with diagonal packet squares',squares
if __name__=='__main__':
    with open(sys.argv[1]) as h:print(packet_test(h.readlines()))
