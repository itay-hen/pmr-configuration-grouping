"""Exact fixed-grid transfer check for one eight-state block and eight probes."""
import numpy as np
from sampler import BETA,GCOUP,X,H,field_matrix,T
from exact import adjacency
from scipy.linalg import eigh,expm
from scipy.special import logsumexp
M=8
z=1.-2*((np.arange(2**M)[:,None]>>np.arange(M))&1)
v=((np.eye(8)[:,:5]-1/8)@field_matrix(1)@z.T).ravel()
base=logsumexp(BETA*np.linalg.eigvalsh(adjacency(T)))+M*np.log(2*np.cosh(BETA*H))
for r in (8,32):
    dt=BETA/r
    E=expm(dt*adjacency(T))
    for j in range(M): E=np.kron(E,expm(dt*X))
    d=np.exp(.5*dt*GCOUP*v)
    K=d[:,None]*E*d[None,:]
    lam,U=eigh(K)
    assert lam.min()>0
    aa=r*np.log(lam); normal=logsumexp(aa)
    slope=BETA*v@((U*U)@np.exp(aa-normal))
    print('r',r,'log ratio',normal-base,'derivative',slope)
