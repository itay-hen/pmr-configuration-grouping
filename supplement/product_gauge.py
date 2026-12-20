"""Joint product-basis and free diagonal gauge search. Finite diagnostics only."""
import numpy as np
from scipy.optimize import minimize,check_grad
from functools import reduce
I=np.eye(2);X=I[::-1];Z=np.diag([1.,-1.]);Y=1j*X@Z
def tensor(*ops):return reduce(np.kron,ops)
def instance(m,lam,kappa=.02):
    h=(.2*tensor(I,Z,I)+1.35*tensor(Z,Z,I)+1.65*tensor(I,Z,Z)+.5*tensor(Z,I,I)
       +.3*tensor(I,I,Z)-tensor(Z,I,Z)+lam*(tensor(X,I,I)+tensor(Y,Y,I))+tensor(I,I,X))
    if m==1:return h
    p=tensor(Z,I,Z)
    return tensor(h,np.eye(8))+tensor(np.eye(8),h)-kappa*tensor(p,p)
def problem(m,lam,kappa=.02):
    H=instance(m,lam,kappa)
    n=3*m; d=2**n; norm=np.vdot(H,H).real
    ix=np.arange(d)
    def cost(v):
        t=v[:n]; p=v[n:2*n]; ph=np.exp(1j*v[2*n:])
        U=tensor(*[(np.cos(a/2)*I-1j*np.sin(a/2)*Y)*np.exp(-.5j*b*Z.diagonal()) for a,b in zip(t,p)])
        A=U@H@U.conj().T
        B=ph[:,None]*A*ph.conj()
        R=B.real.clip(min=0)+1j*B.imag
        np.fill_diagonal(R,0)
        f=np.vdot(R,R).real/norm
        C=ph[:,None]*R.conj()*ph.conj()
        g=np.empty_like(v)
        g[2*n:]=-4*(R.conj()*B).imag.sum(1)/norm
        # For a local generator G, dA = -i [G,A]/2. Use Hermiticity.
        D=A@C.T
        for j,a in enumerate(t):
            k=1<<(n-1-j); b=ix[(ix&k)==0]; c=b+k
            g[j]=2*(1j*(D[b,c]-D[c,b])).imag.sum()/norm
            g[n+j]=2*(np.cos(a)*(D[b,b]-D[c,c])+np.sin(a)*(D[c,b]+D[b,c])).imag.sum()/norm
        return f,g
    return cost
if __name__=="__main__":
    rng=np.random.default_rng(32217)
    for m,lam,count in [(1,1,96),(2,3,32)]:
        n=m*3;cost=problem(m,lam);vals=[];success=0
        for j in range(count):
            v=rng.uniform(-np.pi,np.pi,2*n+2**n)
            if j==0:
                diff=check_grad(lambda x:cost(x)[0],lambda x:cost(x)[1],v)
                assert diff<1e-5,diff
                print('gradient error',diff,flush=True)
            r=minimize(cost,v,jac=True,method="L-BFGS-B",options=dict(maxiter=1200,ftol=1e-14,gtol=1e-9))
            if r.fun<1e-11:print("candidate",j,r.fun,flush=True)
            vals.append(r.fun);success+=int(r.success)
        print('cells',m,'lambda',lam,'runs',count,'converged',success,'min',min(vals),'median',np.median(vals),flush=True)
