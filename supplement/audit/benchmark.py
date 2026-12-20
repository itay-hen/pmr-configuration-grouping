"""Open-chain thermodynamics by deterministic small-sector traces and a spatial remainder bound."""
import numpy as np
from scipy.linalg import eigh
from itertools import product
from math import exp,tanh,sqrt
beta=8.; D=.6; J=.02; j=.8
s=1+j*j+1.21+.81;u=1.21+.81+j*j*.81
def traces(n):
    idx=np.arange(2**n)
    flip=idx^(1<<np.arange(n)[:,None])
    z=1-2*((idx>>np.arange(n)[:,None])&1)
    pair=(z[1:]*z[:-1]).sum(0)
    diagonal=J*pair-D*z.sum(0)
    total=np.zeros(3)
    # Common exponential rescaling. Keep both orientations of every sign array.
    for sig in product([-1,1],repeat=n):
        r=np.array(sig)
        a=np.sqrt(s+2*r*sqrt(u))
        da=j*(1+r*.81/sqrt(u))/a
        H=np.diag(diagonal)
        H[idx,flip]=a[:,None]
        e,U=eigh(H,driver='evd',overwrite_a=True,check_finite=False)
        w=np.exp(beta*(e-2.75*n))
        W=U*np.sqrt(w)
        yy=sum(da[i]*np.einsum('ij,ij',W,W[flip[i]]) for i in range(n))
        pp=pair@np.einsum('ij,ij->i',W,W)
        total+=np.array([sum(w),yy,pp])
    return total[1:]/total[0]
def errors(n,m):
    b=beta*J; t=tanh(b)
    C=.45*exp(4*b)
    return np.array([sum((n-k+1)*C*(5*(k-2)*b*b*t**(k-3)+4*b*t**(k-2)) for k in range(m+1,n+1))/n,
                     sum((n-k+1)*(2*(k-3)*b*b*t**(k-4)+2*b*t**(k-3)) for k in range(m+1,n+1))/(n-1)])
if __name__=='__main__':
    np.set_printoptions(precision=12)
    T={}
    for k in [2,4,7,8,9]:
        T[k]=traces(k)
        print('exact sector calculation n',k,'YY, PP',T[k]/[k,k-1],flush=True)
        if k>=8:
            for n in [16,32]:
                est=(T[k]+(n-k)*(T[k]-T[k-1]))/[n,n-1]
                print('m',k,'n',n,'estimates',est,'spatial errors <=',errors(n,k),flush=True)
