"""Independent stress tests for the new claims in III-V. Run with assertions."""
from itertools import product, permutations
from math import factorial, exp, tanh
import numpy as np
from scipy.linalg import expm
from mpmath import iv
iv.dps=40
rng=np.random.default_rng(70191)

# Assemble each oriented hop by annihilation followed by creation in bit order.
def fock(N,unitary):
    states=[s for s in range(64) if s.bit_count()==N]
    Q=np.array([[s&1,s>>1&1,(s>>2&3).bit_count(),s>>4&1,s>>5&1] for s in states])
    W=unitary.conj().T@np.array([[1,.6],[0,.8]])
    H=np.zeros((len(Q),len(Q)),complex)
    for a,b,w in [(0,1,1),(5,4,1)]+[(i+2,c,W[i,j]) for i in range(2) for j,c in enumerate((1,4))]:
        for k,s in enumerate(states):
            if not (s>>a&1) and (s>>b&1):
                x=s^(1<<b)
                l=states.index(x|(1<<a))
                H[l,k]=w*(-1)**((s%2**b).bit_count()+(x%2**a).bit_count())
                H[k,l]=H[l,k].conjugate()
    return H,Q

H,Q=fock(3,np.eye(2))
def proj(y):return (Q==y).all(1)
y=np.array([1,1,1,0,0]);T=np.diag(proj(y))
for hop in '34 45 23 34 43 54 12 23 32 21 43 32'.split():
    i,j=map(int,hop)
    y[i-1]-=1;y[j-1]+=1
    T=proj(y)[:,None]*(H@T)
assert abs(np.trace(T)+144/625)<1e-13
print('III negative witness at three particles',np.trace(T))

theta=np.arccos(.6)/2-np.pi/4
Ulist=[np.eye(2),np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])]
for _ in range(30):
    Ulist.append(np.linalg.qr(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)))[0])
ratios=[];minp=1; tests=0
for U in Ulist:
    H,Q=fock(2,U); X=Q[:,2]-1
    p=max(np.prod(np.abs(U.conj().T@np.array([[1,.6],[0,.8]]))**2,axis=0))
    minp=min(minp,p)
    assert p>=.09-1e-14
    for beta,J in [(.6,0),(1.1,-.25),(2.,.31)]:
        b=beta*abs(J)
        free=np.trace(expm(beta*H)).real
        delta=24*.09*beta**6/factorial(6)
        for _ in range(3):
            cuts=np.diff(np.r_[0,np.sort(rng.random(5)),1])*beta
            fields=J*rng.integers(-1,2,(6,2)).sum(1)
            def value(B):
                M=np.eye(len(B))
                for dt,h in zip(cuts,fields):
                    M=expm(dt*(B+np.diag(h*X)))@M
                return np.trace(M)
            S,A=value(H),value(abs(H))
            assert abs(S.imag)<1e-10 and 0<S.real<=exp(2*b)*free+1e-10
            assert A-S.real>=exp(-2*b)*delta-1e-10
            tests+=1
        if beta==1.1:
            I=np.eye(len(H))
            def coupled(B):
                return np.exp(beta*np.linalg.eigvalsh(np.kron(I,B)+np.kron(B,I)+J*np.diag(np.kron(X,X)))).sum()
            ratios.append(coupled(H)/coupled(abs(H)))
            assert ratios[-1]<=(1+exp(-4*b)*delta/free)**-2
assert abs(minp-.09)<1e-14
print('III conditional tests',tests,'min max(p)',minp,'two-unit ratios',min(ratios),max(ratios))

M=[s*np.eye(8,dtype=int)[np.arange(8)^i] for i,s in [(1,1),(2,1),(4,1),(7,-1)]]
count=sum(np.trace(a@b@c@d) for a,b,c,d in permutations(M))
assert count==-192 and all(np.trace(np.linalg.matrix_power(sum(M),k))>=0 for k in range(15))
print('IV refined/coarse at q=4',count,np.trace(np.linalg.matrix_power(sum(M),4)))
def cosh(z):return (iv.exp(z)+iv.exp(-z))/2
a,b,c,d=map(iv.mpf,['1','.8','1.1','.9'])
S=a*a+b*b+c*c+d*d;u=a*a*c*c+a*a*d*d+b*b*d*d
h=lambda y:iv.sqrt(iv.mpf('.36')+y)
R=16*sum(cosh(8*h(S+i*2*iv.sqrt(u))) for i in [-1,1])
A=2*sum(cosh(8*h((a*i+b*j+c*k+d*l)**2)) for i,j,k,l in product([-1,1],repeat=4))
base=R/A*iv.exp(iv.mpf('.32'))
assert base<iv.mpf('.0005033') and iv.mpf('.0005033')**32<iv.mpf('3e-106')
print('IV interval upper base',base)
F=sum(b*(1+i*d*d/iv.sqrt(u))*(iv.exp(8*h(S+i*2*iv.sqrt(u)))-iv.exp(-8*h(S+i*2*iv.sqrt(u))))/h(S+i*2*iv.sqrt(u)) for i in [-1,1])*8/R
assert 0<F<iv.mpf('.45')
print('V mean free F',F)
B=iv.mpf('.16')
t=(iv.exp(2*B)-1)/(iv.exp(2*B)+1)
for n,U,V in [(16,'1.26e-6','3.60e-6'),(32,'2.11e-6','5.84e-6')]:
    f=sum((n-k+1)*iv.mpf('.45')*iv.exp(4*B)*(5*(k-2)*B**2*t**(k-3)+4*B*t**(k-2)) for k in range(10,n+1))/n
    g=sum((n-k+1)*(2*(k-3)*B**2*t**(k-4)+2*B*t**(k-3)) for k in range(10,n+1))/(n-1)
    assert f<iv.mpf(U) and g<iv.mpf(V)
    print('V spatial bounds',n, f,g)
# Stress the prediction by direct enumeration for heterogeneous 3-state chains.
for _ in range(24):
    n=7
    fields=rng.uniform(-3,3,(n,3))
    features=rng.uniform(-1,1,(n,3,4))
    score=rng.exponential(size=(n,3))
    score*=.44/((np.exp(fields)*score).sum(1)/np.exp(fields).sum(1))[:,None]
    J=rng.choice([-.16,.16])
    def E(i,j):
        ids=np.indices((3,)*(j-i)).reshape(j-i,-1)
        row=np.arange(i,j)[:,None]
        x=features[row,ids]
        g=(x[1:]*x[:-1]).mean(2).sum(0)
        w=np.exp(fields[row,ids].sum(0)+J*g)
        return np.array([w@score[row,ids].sum(0),w@g])/w.sum()
    for k in range(4,n+1):
        D=E(0,k)-E(1,k)-E(0,k-1)+E(1,k-1)
        b=abs(J);t=tanh(b)
        assert abs(D[0])<=.45*exp(4*b)*(5*(k-2)*b*b*t**(k-3)+4*b*t**(k-2))
        assert abs(D[1])<=2*(k-3)*b*b*t**(k-4)+2*b*t**(k-3)
print('V 96 independent finite path-space second differences passed')

