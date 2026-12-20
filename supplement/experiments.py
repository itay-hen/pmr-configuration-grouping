"""Independent checks of the three new Monte Carlo examples. Python 3.11+."""
import numpy as np, math
from scipy.linalg import hadamard,eigh
from itertools import combinations
from functools import reduce
rng=np.random.default_rng(617923)
def thermal(A,beta):
    w,u=eigh(A)
    p=np.exp(beta*(w-w.max()))
    return p.sum()*np.exp(beta*w.max()),(u*(p/p.sum()))@u.T.conj()
def circuit():
    th=np.arange(5)*2*np.pi/5
    T=np.c_[np.ones(5),np.cos(th),np.sin(th)]
    B=np.zeros((8,8));B[:5,5:]=T;B[5:,:5]=T.T
    bit=(np.arange(256)[:,None]>>np.arange(8))&1
    X=(np.sum(bit[:,None,:]!=bit[None,:,:],axis=2)==1)*.3
    V=(np.eye(8)[:,:5]-.125)@hadamard(8)[:5]@(1-2*bit.T)*.04/np.sqrt(8)
    A=np.kron(B,np.eye(256))+np.kron(np.eye(8),X)
    Z,rho=thermal(A+np.diag(V.ravel()),6)
    Z0=thermal(B,6)[0]*thermal(X,6)[0]
    print('block exact N=1',Z/Z0,rho.diagonal()@V.ravel(),flush=True)
def measure(x):
    return x.mean(),x.std(ddof=1)/np.sqrt(len(x))
def ring(L,beta,V,phi):
    # Build the two-fermion matrix with the boundary sign by Fock parity.
    m=L//2
    S=[(1<<a)+(1<<b) for a,b in combinations(range(L),2)]
    T=np.zeros((len(S),len(S)),complex)
    for j,w in enumerate(S):
        for a in range(L):
            b=(a+1)%L
            if w>>a&1 and not w>>b&1:
                v=w^(1<<a)
                sign=(-1)**((w%2**a).bit_count()+(v%2**b).bit_count())
                T[S.index(v^(1<<b)),j]=np.exp(1j*phi/L)*sign
    E=np.diag([V*(min(b-a,L-b+a)==1) for a,b in combinations(range(L),2)])
    Z,rho=thermal(T+T.conj().T-E,beta)
    score=np.trace(rho@(1j*(T-T.conj().T)/L)).real
    phase=Z/thermal(abs(T+T.conj().T)-E,beta)[0]
    # Shift by V I. Count stays at d>1, jumps between neighbors.
    # Keep (expansion order, jump count, antipode flag); sample its marginal.
    A=np.diag(np.r_[0,np.full(m-1,V)])
    B=np.eye(m,k=1);B[-2,-1]=np.sqrt(2);B+=B.T
    k=np.arange(L); ang=(phi-np.pi*k)/L;c=2*np.cos(ang);dc=-2*np.sin(ang)/L
    prob=[]; response=[]
    for keep in (False,True):
        # For the hit flag propagate an automaton without subtracting near-equal traces.
        W=np.zeros((2,1,m,m))
        for i in range(m):W[int(i==m-1),0,i,i]=1
        for n in range(241):
            a=np.trace(W[int(keep)],axis1=-2,axis2=-1)
            for q in np.flatnonzero(a):
                assert q%2==0
                mask=k%2==1 if keep else k>=0
                z=sum(c[mask]**q)
                prob.append(a[q]*z)
                response.append((q*sum(c[mask]**(q-1)*dc[mask])/z/beta) if q else 0.)
            U=np.zeros((2,n+2,m,m))
            U[:,:-1]+=W@A;U[:,1:]+=W@B
            U[1,:,:,-1]+=U[0,:,:,-1];U[0,:,:,-1]=0
            W=U*(beta/(n+1))
    p=np.array(prob); Zg=p.sum()*np.exp(-V*beta);p/=p.sum()
    assert abs(Zg/Z-1)<1e-10 and abs(p@response-score)<1e-11
    est,se=measure(rng.choice(response,size=50000,p=p))
    print('ring',L,beta,V,phi/np.pi,'phase',phase,'exact',score,'mc',est,'se',se,flush=True)
    assert abs(est-score)<6*se+1.e-12
def compass(beta):
    I=np.eye(2);X=I[::-1];Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1])
    ops=np.array([reduce(np.kron,[M if j in (i,i+1) else I for j in range(5)]) for i,M in enumerate([X,Y,X,Y])])
    J=np.array([1.,.8,1.1,.9]);D=.6
    A=J@ops.reshape(4,-1);A=A.reshape(32,32)-D*reduce(np.kron,[I,Z,I,Z,I])
    z,rho=thermal(A,beta)
    raw=z/thermal(abs(A)-np.diag(abs(A.diagonal()))+np.diag(A.diagonal()),beta)[0]
    exact=np.trace(ops[1]@rho).real
    # Expand cosh from H^2. Scalar D^2 or Ji^2, matched pairs from the four-path rule.
    u=np.r_[D**2,J**2];w=np.array([J[0]**2*J[2]**2,J[0]**2*J[3]**2,J[1]**2*J[3]**2])
    mass=[];params=[];t=1.
    for ell in range(81):
        for b in range(ell//2+1):
            mass.append(t*math.comb(ell,2*b)*u.sum()**(ell-2*b)*(4*w.sum())**b)
            params.append((ell-2*b,b))
        t*=beta**2/(2*ell+1)/(2*ell+2)
    assert abs(sum(mass)*32/z-1)<1e-10
    a,b=np.array(params)[rng.choice(len(mass),size=50000,p=mass/np.sum(mass))].T
    k2=2*(rng.binomial(a,u[2]/u.sum())+rng.binomial(b,w[2]/w.sum()))
    est,se=measure(k2/(beta*J[1]))
    print('compass',beta,'sign',raw,'exact',exact,'mc',est,'se',se,flush=True)
    assert abs(est-exact)<6*se
if __name__=='__main__':
    circuit()
    for L,beta in [(6,6),(8,10),(12,18)]:
        for f in (.25,.5,.75):ring(L,beta,1.,np.pi*f)
    for beta in (1,2,4,8):compass(beta)

