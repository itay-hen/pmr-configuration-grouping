"""Independent graph balance test, including the singular limit of vanishing coupling."""
from product_gauge import instance,tensor,problem,I,X,Y,Z
from itertools import product
from scipy.optimize import minimize,minimize_scalar
import numpy as np
P=tensor(Z,I,Z)
rng=np.random.default_rng(95109)
def balanced(H,tol=1e-9):
    # For H[i,j] require d_j=-d_i H_ij/|H_ij|, so d_i H_ij conj(d_j) is negative.
    d=np.zeros(len(H),complex)
    for i in range(len(H)):
        if d[i]:continue
        d[i]=1
        todo=[i]
        while todo:
            j=todo.pop()
            for k in np.flatnonzero(abs(H[j])>tol):
                if k==j:continue
                target=-d[j]*H[j,k]/abs(H[j,k])
                if d[k] and abs(target-d[k])>1e-6:return False
                if not d[k]:d[k]=target;todo.append(k)
    return True
def Yrot(t):return I*np.cos(t/2)-1j*Y*np.sin(t/2)
def Zrot(t):return I*np.cos(t/2)-1j*Z*np.sin(t/2)
def mat(angles,complex_axes):
    R=[]
    for t in angles:
        U=Yrot(t)
        if complex_axes:
            u,v=rng.uniform(-np.pi,np.pi,2)
            U=Zrot(u)@U@Zrot(v)
        R.append(U)
    return tensor(*R)
def check():
    # Include shifts coming from fixed outside cells.
    H2=instance(2,3)
    cross=(np.arange(64)[:,None]^np.arange(64))
    both=(cross//8!=0)&(cross%8!=0)
    L=instance(2,3,0)+.018*tensor(P,np.eye(8))-.014*tensor(np.eye(8),P)
    for cmplx in [False,True]:
        n=0
        for a in product([0,np.pi/2,0.739],repeat=6):
            U=mat(a,cmplx)
            assert not balanced(U@H2@U.T.conj())
            # Test K>0 even in the limit kappa->0, where cross entries
            # must be divided by kappa before testing their phases.
            A=U@L@U.T.conj()
            A[both]=(-U@tensor(P,P)@U.T.conj())[both]
            assert not balanced(A)
            n+=1
        print('complex phases',cmplx,'axis strata',n,'finite & limiting tests passed')
    for _ in range(2000):
        U=mat(rng.uniform(-np.pi,np.pi,6),True)
        assert not balanced(U@H2@U.T.conj())
    print('2000 random complex products failed balance as required')
    # Positive control: sign-free when the parity bond is absent.
    rot=np.arctan2(3,-.5)
    U=mat([rot,0,0]*2,False)
    assert balanced(U@instance(2,3,0)@U.T.conj())
    assert not balanced(U@H2@U.T.conj())
    print('disconnected positive control and connected negative control passed')
def scan():
    pat=np.array([(-1)**(c+a*(1-b)) for a,b,c in product([0,1],repeat=3)])
    phase=np.angle(np.kron(pat,pat).astype(complex))
    for k in [.002,.01,.02,.05,.1,.2,.3]:
        def cost(t):
            x=1/(1+t*t)
            return .5*x*x+x*sum(max(0,3*t+d*k*t*np.sqrt(x)-.85)**2 for d in [-1,1])/(4*k*k)
        f=problem(2,3,k)
        def parameters(t):
            return np.r_[[np.arctan2(1,-t),0,0]*2,np.zeros(6),phase]
        H=instance(2,3,k)
        w=64*k*k/(H**2).sum()
        for t in np.linspace(.24,.29,41):
            assert abs(f(parameters(t))[0]/w-cost(t))<1e-9
        opt=minimize_scalar(cost,method='bounded',bounds=(.24,.29),options={'xatol':1e-14})
        r=minimize(f,parameters(opt.x),jac=True,method='L-BFGS-B',options={'gtol':1e-13,'ftol':1e-16,'maxiter':5000})
        print('k',k,'t',opt.x,'trial / bond',opt.fun,'all axes / bond',r.fun/w,'residual',r.fun,'converged',r.success)
if __name__=='__main__':check();scan()
