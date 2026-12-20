"""Exact checks for the dense model and the two-qubit dimer. Run with Python, NumPy, SciPy."""
import numpy as np
from scipy.linalg import hadamard, eigvalsh, expm, block_diag
from scipy.special import logsumexp
import itertools
def five():
    t = 2*np.pi*np.arange(5)/5
    T = np.c_[np.ones(5), np.cos(t), np.sin(t)]
    T[0,2] = 0
    return T
def adjacency(T):
    n,m=T.shape
    return np.block([[np.zeros((n,n)),T],[T.T,np.zeros((m,m))]])
def gram_test():
    T=five()
    G=T@T.T
    C=np.roll(np.eye(5),1,axis=0)
    H=np.ones((5,5))-2*(C+C.T)
    print("Horn inner product",np.sum(H*G),"min G",G.min())
    print("top singular values",np.linalg.norm(T,2),np.linalg.norm(abs(T),2))
    print("uniform lower bound",np.linalg.norm(abs(T).sum(axis=0))/np.sqrt(5))
    assert G.min()>0 and np.sum(H*G)<-1
    # Exhaust all cyclic words on active states through four excursions
    # and literally sum the hidden labels on each excursion.
    n=0; worst=0
    for k in range(1,5):
        mids=np.array(list(itertools.product(range(3),repeat=k)))
        for word in itertools.product(range(5),repeat=k):
            a=np.array(word)
            b=np.roll(a,-1)
            raw=np.prod(T[a,mids]*T[b,mids],axis=1).sum()
            grouped=G[a,b].prod()
            worst=max(worst,abs(raw-grouped))
            n+=1
    print("exhaustive words",n,"max abs error",worst)
    assert worst<1.e-11
    # Closed directed trajectories have an extra d-m all-idle histories.
    # Check the correction even for a noncommuting series of local diagonal fields.
    K=np.block([[np.zeros((5,5)),np.eye(5)],[G,np.zeros((5,5))]])
    rng=np.random.default_rng(47)
    err=[]
    for rep in range(100):
        P=np.eye(8); R=np.eye(10); idle=0
        for i in range(7):
            v=rng.normal(size=6)
            dt=rng.uniform(0,.6)
            P=P@expm(dt*(adjacency(T)+np.diag(np.r_[v[:5],[v[5]]*3])))
            R=R@expm(dt*(K+np.diag(np.r_[v[:5],[v[5]]*5])))
            idle+=dt*v[5]
        err.append(abs((np.trace(R)-2*np.exp(idle))/np.trace(P)-1))
    print("100 transfer tests max relative error",max(err))
    assert max(err)<1.e-11
def dense():
    beta=6.; h=.3; g=.04
    M=8
    z=1.-2*((np.arange(2**M)[:,None]>>np.arange(M))&1)
    field=(np.eye(8)[:,:5]-1/8)@hadamard(M)[:5]@z.T/np.sqrt(M)
    probes=np.zeros((2**M,2**M))
    for j in range(M):
        rows=np.arange(2**M)
        probes[rows,rows^(1<<j)]=h
    def logZ(T):
        A=np.kron(adjacency(T),np.eye(2**M))+np.kron(np.eye(8),probes)
        A[np.diag_indices_from(A)]+=g*field.ravel()
        return logsumexp(beta*eigvalsh(A))
    direct=logZ(five()); absolute=logZ(abs(five()))
    free=logsumexp(beta*eigvalsh(adjacency(five())))+M*np.log(2*np.cosh(beta*h))
    print("N=1 log Z, log Zabs, average sign, log Z/Z0",direct,absolute,np.exp(direct-absolute),direct-free)
def dimers():
    a,b,c,d,h,J=1.,.3,1.2,.2,.4,-.45
    T=np.array([[a,b-c],[b+c,a]])
    print("dimer Gram",T@T.T)
    for n in range(1,6):
        S=4**n
        v=np.arange(S)
        z=1-2*((v[:,None]>>(2*np.arange(n)+1))&1)
        w=1-2*((v[:,None]>>(2*np.arange(n)))&1)
        diag=(h*z+d*(1+z)*w).sum(axis=1)+J*(z[:,1:]*z[:,:-1]).sum(axis=1)
        F=np.linalg.solve(np.linalg.cholesky(T@T.T),T)
        assert np.allclose(F@F.T,np.eye(2))
        def levels(t):
            A=np.diag(diag)
            for i in range(n):
                A+=np.kron(np.kron(np.eye(4**i),adjacency(t)),np.eye(4**(n-i-1)))
            return eigvalsh(A)
        l=levels(T); p=levels(abs(T)); q=levels(np.linalg.cholesky(T@T.T))
        assert np.allclose(l,q)
        print("dimers",n,"sign beta=1,2,4",*[np.exp(logsumexp(k*l)-logsumexp(k*p)) for k in (1,2,4)])
if __name__=='__main__':
    gram_test(); dimers(); dense()
