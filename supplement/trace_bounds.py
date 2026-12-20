"""Calculate the free factors and test them against full one-block traces.
Use --full to include dense diagonalization. Interval checks use the singular
values of T and |T| via their exact 3 by 3 column Gram matrices or Taylor series."""
import numpy as np,sys
from scipy.linalg import hadamard,eigh,eigvalsh
from math import tanh,cosh,exp,sqrt
beta=6;h=.3
a=2*np.pi*np.arange(5)/5
T=np.column_stack([np.ones(5),np.cos(a),np.sin(a)])
B=np.zeros((8,8));B[:5,5:]=T;B[5:,:5]=T.T
P=np.diag(np.r_[np.full(5,53/64),np.full(3,5/64)])
def tr(A):return np.exp(beta*eigvalsh(A)).sum()
def bound(A,g):
    return tr(A+.5*g*g*tanh(beta*h)/h*P)/tr(A)
def full(g):
    # Build using Kronecker operators, varying the probe coupling to check the variance bound.
    def embed(bit,mat):
        return np.kron(np.eye(1<<bit),np.kron(mat,np.eye(1<<(7-bit))))
    X=h*sum(embed(i,np.array([[0,1],[1,0]])) for i in range(8))
    V=sum(np.kron(np.diag(np.eye(8)[j]-.125),sum(hadamard(8)[j,i]*embed(i,np.diag([1,-1])) for i in range(8))) for j in range(5))*g/sqrt(8)
    H=np.kron(B,np.eye(256))+np.kron(np.eye(8),X)
    e,U=eigh(H+V)
    w=np.exp(beta*e)
    Y=V.diagonal()@((U**2)@w)/w.sum()
    R=w.sum()/(tr(B)*tr(X))
    Rabs=tr(abs(H)+V)/(tr(abs(B))*tr(X))
    rel=tr(H+2*V)/(tr(B)*tr(X)*R**2)-1
    assert 1<=R<=bound(B,g) and 1<=Rabs<=bound(abs(B),g)
    assert 0<=rel<=bound(B,2*g)-1
    print('ED',g,'R',R,'logR',np.log(R),'V',Y,'Rabs',Rabs,'sign',r0*R/Rabs,'relvar',rel,flush=True)
def path_tests():
    rng=np.random.default_rng(99041)
    for j in range(4000):
        n=rng.integers(1,18);he=rng.uniform(.01,2);ts=beta*rng.dirichlet(np.ones(n));fs=rng.normal(size=n)
        M=np.eye(2)
        for t,f in zip(ts,fs):
            s=np.hypot(he,f)
            A=np.array([[f,he],[he,-f]])
            M=(cosh(s*t)*np.eye(2)+np.sinh(s*t)/s*A)@M
        val=np.trace(M)/(2*cosh(he*beta))
        upper=np.exp(tanh(beta*he)/(2*he)*(ts@(fs**2)))
        assert 1-1e-11<=val<=upper*(1+1e-11)
    print('4000 independent single-probe path checks')
r0=tr(B)/tr(abs(B))
print('r0',r0)
for g in (.04,.2,.4):
    low=r0/bound(abs(B),g);high=r0*bound(B,g)
    print('g',g,'low',low,'high',high,'moment',bound(B,2*g))
    for n in (1,2,4,8,16,32):
        print('N',n,'sign',low**n,high**n,'var',bound(B,2*g)**n-1)
    if '--full' in sys.argv:full(g)
path_tests()
