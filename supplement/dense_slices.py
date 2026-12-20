"""Test the two-bank matrix-element identity and the trace-norm step.
Uses minimal two-level features, for which the slice lemma is unchanged.
The circuit uses two distant pairs, each mixing both banks, plus a probe
pair. The test does not assume the transformed full matrix is VGP.
"""
import numpy as np
from itertools import product
rng=np.random.default_rng(11439)
def U():
    a=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
    return np.linalg.qr(a)[0]
def kron(a,b,c):
    return np.kron(np.kron(a,b),c)
X=np.array([[0,1],[1,0]])
Z=np.diag([1,-1])
I=np.eye(2)
J=np.eye(4)
D=Z/2
P=np.kron(D,I)
Q=np.kron(I,D)
probe=(np.kron(Z,I),np.kron(I,Z))
worst=0
count=0
ratios=[]
for trial in range(32):
    a,b,c=U(),U(),U()
    T=kron(a,b,c)
    # Position order = first bank site 0, second bank site 0,
    # first bank site 1, second bank site 1, and two probes.
    V=rng.choice([-1,1],size=(2,2,2))
    H=np.zeros((64,64))
    for i,j,s in product(range(2),repeat=3):
        H+=V[i,j,s]*kron((P if i==0 else J)@(Q if j==0 else J),
                           (P if i==1 else J)@(Q if j==1 else J),probe[s])
    H+=kron(np.kron(X,I),J,J)+kron(J,np.kron(I,X),J)+kron(J,J,np.kron(X,I))
    H=(T@H@T.conj().T).reshape(4,4,4,4,4,4)
    A,B=[(u@P@u.conj().T,u@Q@u.conj().T) for u in [a,b]]
    z=[c@w@c.conj().T for w in probe]
    for x,y,u,v in product(range(4),repeat=4):
        if x==y or u==v: continue
        F=H[x,u,:,y,v,:]
        measured=np.array([np.trace(F@op)/4 for op in z])
        predicted=V[0,1,:]*A[0][x,y]*B[1][u,v]+V[1,0,:]*B[0][u,v]*A[1][x,y]
        worst=max(worst,np.max(np.abs(measured-predicted)))
        assert np.allclose(measured,predicted,rtol=0,atol=1e-12)
        w=np.abs(F).sum()/4
        trnorm=np.linalg.svd(F,compute_uv=False).mean()
        assert w+1e-12>=trnorm and trnorm+1e-12>=np.linalg.norm(measured)/np.sqrt(3)
        ratios.append(np.linalg.norm(measured)/w)
        count+=1
print(count,'complex double-change slices, max residual',worst,'max norm(f)/w',max(ratios))
