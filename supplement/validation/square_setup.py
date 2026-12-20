"""Parity-cell benchmark. Generate spectral data and independent full-space controls."""
import numpy as np,scipy.sparse as sp
from functools import reduce
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
I=np.eye(2); Z=np.diag([1.,-1]); X=I[::-1];Y=1j*X@Z
def k(*ops):return reduce(np.kron,ops)
a,c,d=k(Z,I,I),k(I,Z,I),k(I,I,Z)
P=a@d
H=(.2*np.eye(8)+1.35*a+1.65*d)@c+.5*a+.3*d-P+3*(k(X,I,I)+k(Y,Y,I).real)+k(I,I,X)
S=(np.eye(8)+P)/2
w,U=np.linalg.eigh(H+.08*S)
np.savetxt('spectrum.dat',np.vstack((w-w[0],U[np.diag(P)==1])),fmt='%.18e')
def calc(n,J):
    edges=[(0,1)] if n==2 else [(0,1),(1,2),(2,0)]
    def site(A,i):
        return sp.kron(sp.kron(sp.eye(8**i),A),sp.eye(8**(n-1-i)),format='csr')
    D=sum(site(P,i)@site(P,j) for i,j in edges)
    A=sum(site(H,i) for i in range(n))-J*D
    E,M=np.linalg.eigh(A.toarray())
    prob=np.square(M)@(np.exp(-4*(E-E[0]))/np.exp(-4*(E-E[0])).sum())
    print(n, 'P,PP,SS',site(P,0).diagonal()@prob,D.diagonal()@prob/len(edges), (site(S,0)@site(S,1)).diagonal()@prob)
    return [site(P,0).diagonal()@prob,D.diagonal()@prob/len(edges),(site(S,0)@site(S,1)).diagonal()@prob]
np.savetxt('controls.dat',[calc(2,.04),calc(3,.02)])
print('uncoupled at true H')
w,U=np.linalg.eigh(H)
m=np.diag(P)@np.square(U)@np.exp(-4*(w-w[0]))/np.exp(-4*(w-w[0])).sum()
print('P PP SS',m,m**2,(1+m)**2/4)
