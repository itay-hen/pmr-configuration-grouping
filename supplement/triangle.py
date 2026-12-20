"""Stress-test the driver-only obstruction by explicit conjugation."""
import numpy as np
from scipy.stats import unitary_group
from functools import reduce
rng=np.random.default_rng(92016)
I=np.eye(2);Z=np.diag([1,-1]);X=I[::-1];Y=1j*X@Z
def k(*a):return reduce(np.kron,a)
P=k(Z,I,Z)
H=.2*k(I,Z,I)+1.35*k(Z,Z,I)+1.65*k(I,Z,Z)+.5*k(Z,I,I)+.3*k(I,I,Z)-P+3*(k(X,I,I)+k(Y,Y,I))+k(I,I,X)
L=k(H,np.eye(8))+k(np.eye(8),H)-.02*k(P,P)
for _ in range(2000):
    W=[];idx=[]
    for e in (1,-1):
        U=unitary_group.rvs(2,random_state=rng)
        t=(U@Z@U.conj().T)[1,0]
        U=np.diag([1,t.conjugate()/abs(t)])@U
        W.append(k(U,I,I))
        a=(U@(.5*Z+3*X)@U.conj().T)[1,0]
        z=1 if e*a.real>=0 else -1
        idx.append((1-e*z)+(1-z)//2)
    M=k(*W);i=8*idx[0]+idx[1];j=i^32;l=j^4
    T=M[[i,j,l]]@L@M[[i,j,l]].conj().T
    q=-T[1,0]*T[2,1]*T[0,2]
    assert q.real<0 or abs(q.imag)>1e-14
print("2000 driver rotations, 2000 nontrivial triangle phases")
