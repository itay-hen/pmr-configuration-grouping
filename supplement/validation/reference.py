"""Build the two-cell operator from canonical anticommuting matrices independently.
No use of the prefix program for trace calculations.
"""
import numpy as np
from functools import reduce
from itertools import product
from math import exp
from pathlib import Path
base=Path(__file__).resolve().parent
beta=8
I=np.eye(2);Z=np.diag([1,-1])
k=lambda *x:reduce(np.kron,x)
a=[k(*([Z]*i+[np.array([[0,1],[0,0]])]+[I]*(5-i))) for i in range(6)]
N=[x.T@x for x in a]
ix=np.flatnonzero(np.diag(sum(N))==2)
def cut(A):return A[np.ix_(ix,ix)]
L=a[0].T@a[1]+a[1].T@a[2]+(.6*a[2]+.8*a[3]).T@a[4]+a[4].T@a[5]
B=cut(L+L.T)
X=cut(N[2]+N[3]-np.eye(64))
def thermal(A,*O):
    e,U=np.linalg.eigh(A)
    w=np.exp(beta*(e-e[-1]))
    return np.log(sum(w))+beta*e[-1],np.array([np.sum(U*(op@U)*w)/sum(w) for op in O])
def data():
    D=k(X,X)
    def total(B):return k(B,np.eye(15))+k(np.eye(15),B)
    K=total(B)
    l,vals=thermal(K+.02*D,K/2,D)
    la,va=thermal(total(abs(B))+.02*D,K/2,D)
    print('2-unit Fock logZ K G phase',l,*vals,exp(l-la))
    free,obs=thermal(B,B,X)
    print('free logZ K X',free,*obs,'disconnected G',obs[1]**2)
    print('two-unit K G if signs ignored',*thermal(total(abs(B))+.02*D,total(abs(B))/2,D)[1])
    for name,design,ref in [('fermi',{2:128,8:64,32:48,512:32},{2:vals}),('fixed',{2:256,4:256,16:256,32:256},{2:(.449344581367,.054024208571),4:(.449257233385,.054501173155),16:(.449191710258,.054695029706),32:(.449180789737,.054720043482)})]:
        for n,R in design.items():
            arr=np.loadtxt(base/f'{name}{n}.txt',skiprows=int(name=='fixed'))
            assert len(arr)==R and (arr[:,0]==n).all() and (arr[:,1]==np.arange(R)).all()
            m=arr[:,2:5].mean(0);s=arr[:,2:5].std(0,ddof=1)/np.sqrt(R)
            print(name,n,R,'mean',m,'SE',s, 'z', (m[:2]-ref[n])/s[:2] if n in ref else '-')
            if name=='fermi':print('proposals',int(sum(arr[:,5])))
if __name__=='__main__':
    np.set_printoptions(precision=11)
    data()

