"""Fixed-basis (never optimizing) trace comparison and one-sided phase derivative."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from product_gauge import instance,tensor,Y,I
import numpy as np
from scipy.special import logsumexp
t=0.5/3
c=-t/np.sqrt(1+t*t)
U=np.sqrt((1+c)/2)*I-1j*np.sqrt((1-c)/2)*Y
G=np.diag([(-1)**(b3+b1*(1-b2)) for b1 in range(2) for b2 in range(2) for b3 in range(2)])
R=(G@tensor(U,I,I)).real
W=tensor(R,R)
A=W@instance(2,3,0).real@W.T
V=W@(instance(2,3,1)-instance(2,3,0)).real@W.T
A[abs(A)<1e-12]=0;V[abs(V)<1e-12]=0
assert (A-np.diag(A.diagonal())).max()<=0
def phase(H,b):
    C=-abs(H);np.fill_diagonal(C,np.diag(H))
    return np.exp(logsumexp(-b*np.linalg.eigvalsh(H))-logsumexp(-b*np.linalg.eigvalsh(C)))
for beta in [4,10]:
    e,U=np.linalg.eigh(A); w=np.exp(-beta*(e-e[0]))
    rho=(U*w)@U.T/sum(w)
    slope=2*beta*np.sum((A==0)*(1-np.eye(64))*V.clip(min=0)*rho.T)
    print('beta slope fd',beta,slope,(1-phase(A+1e-6*V,beta))/1e-6)
    assert abs(slope-(1-phase(A+1e-6*V,beta))/1e-6)<1e-4
    for h in [.02,.25,.49]:
        H=instance(2,3,h).real
        assert np.max(abs(W@H@W.T-(A+h*V)))<1e-12
        print(h,phase(H,beta),phase(A+h*V,beta))

