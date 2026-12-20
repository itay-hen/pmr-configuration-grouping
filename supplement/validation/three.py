"""Independent sector construction using unordered orbital pairs and exterior products."""
from itertools import combinations
import numpy as np
from scipy import sparse as sp
from scipy.linalg import eigh
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
assert __debug__
def make():
    A=np.zeros((6,6),dtype='int64')
    for i,j,t in [(0,1,5),(1,2,5),(2,4,3),(3,4,4),(4,5,5)]:A[i,j]=A[j,i]=t
    pairs=list(combinations(range(6),2))
    B=np.zeros((15,15),dtype='int64');X=[]
    for k,(i,j) in enumerate(pairs):
        X.append((i in (2,3))+(j in (2,3))-1)
        for a in range(6):
            for u,v,t in [(a,j,A[a,i]),(i,a,A[a,j])]:
                if t and u!=v:B[pairs.index(tuple(sorted((u,v)))),k]+=t if u<v else -t
    U=5*np.eye(15,dtype='int64')
    for j in (4,5):
        ix=[pairs.index((i,j)) for i in [2,3]]
        U[np.ix_(ix,ix)]=[[3,4],[4,-3]]
    T=U.T@B@U
    assert np.array_equal(U.T@U,25*np.eye(15))
    assert all(np.array_equal(U@np.diag([a in pair for pair in pairs]),np.diag([a in pair for pair in pairs])@U) for a in (0,1,4,5))
    assert (T>=0).all() and (T>0).sum()==40 and set(T.ravel())=={0,75,100,125}
    print('B-controlled nonzero offdiagonal pairs',np.count_nonzero(T)//2,'values',np.unique(T)/125)
    return B/5,np.array(X)
B,x=make()
w,U=np.linalg.eigh(abs(B));p=np.exp(8*(w-w.max()))
print('uncoupled absolute G',((x@np.square(U))@p/p.sum())**2)
n=3
B3=sum(sp.kron(sp.kron(sp.eye(15**i),sp.csr_matrix(B)),sp.eye(15**(n-i-1)),format='csr') for i in range(n))
Z=np.stack([y.ravel() for y in np.meshgrid(x,x,x,indexing='ij')])
D=Z[0]*Z[1]+Z[1]*Z[2]
L=B3+sp.diags(.02*D)
w,U=eigh(L.toarray(),driver='evd',overwrite_a=True,check_finite=True)
p=np.exp(8*(w-w.max()));p/=p.sum()
g=D@(np.square(U)@p)/2
k=(w@p-.04*g)/3
print('3 units K G',k,g)
a=np.loadtxt('fermi3.txt')
assert len(a)==256 and (a[:,1]==np.arange(256)).all()
means=a[:,2:5].mean(0);se=a[:,2:5].std(0,ddof=1)/16
print('3 units sample',means,'se',se,'z',(means[:2]-[k,g])/se[:2])
print('attempts',a[:,5].sum())
for n,log,se in [(4,.7905961173631328,.002092545131626622),(32,6.323619484040387,.009044727257249568)]:
    a=np.loadtxt('probe2.txt');b=np.loadtxt('../probe_results.txt',skiprows=1)
    def take(a):return a[(a[:,0]==n)&(a[:,1]==0)][0,3:5]
    x,s=take(a);y,t=take(b)
    print(n,'probe2',x,s,'new vs old',(x-y)/np.hypot(s,t),'new chains vs new probe',(log-np.log(x))/np.hypot(se,s/x))

