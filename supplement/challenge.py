"""Fresh circuit checks. Python 3, numpy, scipy, mpmath. Run with assertions."""
from itertools import product
from fractions import Fraction as Rat
import numpy as np
from scipy.linalg import block_diag
import mpmath as mp
rng=np.random.default_rng(50173)
def unitary(n):
    return np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))[0]
def adj(m): return m.conj().T
def kron(*args):
    z=np.array([[1.]])
    for a in args:z=np.kron(z,a)
    return z
def change(u,a):return u@a@adj(u)
def sn(a,p=2):return (np.linalg.svd(a,compute_uv=False)**p).mean()**(1/p)
Z=np.diag([1.,-1.]);X=np.array([[0.,1.],[1.,0.]])
def lift(a,j,n):
    return kron(np.eye(2**j),a,np.eye(2**(n-j-1)))
def slices():
    # Bank assignment A,B,A,B, then 3 probes. Four independent input
    # pairs are not assumed. Mix both banks in each neighborhood, mix
    # all probes, then act across the unused bank outputs and probes.
    # R,S below are subregions (the first wire of each pair).
    n=7; d=128
    zz=np.array([np.diag(lift(Z,j,n)) for j in range(n)])
    H=sum(lift(X,j,n) for j in range(n))
    chars=np.array(list(product([1,-1], repeat=3)))
    masks=np.array(list(product([0,1],repeat=3)))
    table=np.prod(chars[:,None,:]**masks,axis=-1)
    size=0; worst=np.zeros(5)
    for rep in range(40):
        A,B,C=unitary(4),unitary(4),unitary(8)
        # Realize a rank-1 outcome test on wires 0 and 2. The other
        # five outputs are mixed by a single unitary after the permutation.
        perm=[0,2,1,3,4,5,6]
        U=kron(A,B,C).reshape([2]*7+[128]).transpose(perm+[7]).reshape(d,d)
        V=unitary(32)
        U=kron(np.eye(4),V)@U
        # Probe operators have identical structural supports on the complement.
        # Coefficients are complex after taking the output slice.
        e=rng.choice([-1,1],(2,2,3))
        v=np.einsum('ijs,ik,jk,sk->k',e,zz[[0,2]],zz[[1,3]],zz[4:])
        W=rng.choice([-1,1],(4,3))
        v2=np.einsum('is,ik,sk->k',W,zz[:4],zz[4:])
        H3=change(U,H+np.diag(v)).reshape(2,2,32,2,2,32)
        H2=change(U,H+np.diag(v2)).reshape(2,64,2,64)
        # Independently recover full joint conditional trace via a change of basis.
        R=V@kron(np.eye(4),C)
        p,q=[[np.trace(change(a,lift(Z,j,2)).reshape(2,2,2,2),axis1=1,axis2=3)/2
               for j in range(2)] for a in (A,B)]
        for x,u in product(range(2),repeat=2):
            y=1-x; b=1-u
            F=H3[x,u,:,y,b,:]
            law=np.diag(adj(R)@F@R).reshape(4,8).mean(axis=0)
            fourier=law@table/8
            lin=fourier[[4,2,1]]
            pred=e[0,1]*p[0][x,y]*q[1][u,b]+e[1,0]*p[1][x,y]*q[0][u,b]
            norm1=sn(F,1); w=np.abs(F).sum()/32
            assert np.linalg.norm(lin)/np.sqrt(3)<=np.abs(law).mean()+1e-12<=norm1+2e-12<=w+3e-12
            F2=H2[x,:,y,:]
            R2=kron(np.eye(2),R)
            first=np.diag(adj(R2)@F2@R2).reshape(8,8).mean(axis=0)@chars/8
            val=W[0]*p[0][x,y]+W[1]*p[1][x,y]
            worst=np.maximum(worst,[max(abs(lin-pred)),max(abs(fourier[masks.sum(axis=1)>=2])),
                max(abs(law-fourier[0]-chars@pred)),max(abs(val-first)),abs(fourier[0]-np.trace(F)/32)])
            size+=1
    assert max(worst)<2e-12
    print('Affine test on subregions,',size,'slices. Residuals [two-bank, higher modes, affine, direct, mean]',worst)
    # Now take entire structural cones of the two selected bank inputs.
    # The near input pair feeds a later gate at the two selected outputs,
    # hence its whole cone is used. The three probe cones coincide.
    worst=0; count=0
    for rep in range(12):
        A,B,C=unitary(4),unitary(4),unitary(8)
        U=kron(A,B,C)
        e=rng.choice([-1,1],(2,2,3))
        v=np.einsum('ijs,ik,jk,sk->k',e,zz[[0,2]],zz[[1,3]],zz[4:])
        H3=change(U,H+np.diag(v)).reshape(4,4,8,4,4,8)
        p,q=[[change(a,lift(Z,j,2)) for j in range(2)] for a in (A,B)]
        for x,y,u,b in product(range(4),repeat=4):
            if x==y or u==b:continue
            F=H3[x,u,:,y,b,:]
            law=np.diag(adj(C)@F@C)
            pred=e[0,1]*p[0][x,y]*q[1][u,b]+e[1,0]*p[1][x,y]*q[0][u,b]
            worst=max(worst,max(abs(law-law.mean()-chars@pred)))
            assert np.linalg.norm(pred)/np.sqrt(3)<=sn(F,1)+2e-12
            count+=1
    assert worst<2e-12
    print('Full-cone slices',count,'maximum affine residual',worst)
    # Negative controls. Two new probe factors produce a degree-two
    # coefficient. A controlled diagonal sign can itself do the same.
    z0,z1=chars[:,0],chars[:,1]
    assert np.allclose((z0*z1)@table/8,np.eye(8)[6])
    # X0 X1 Z2 on four qubits, conjugated by CZ(0,3).
    F=kron(X,X,Z,np.eye(2))
    D=np.diag([(-1)**(i*l) for i,j,k,l in product(range(2),repeat=4)])
    block=change(D,F)[:4,12:]
    assert np.allclose(block,kron(Z,Z))
    print('Post-gauge and extra-probe negative controls: quadratic coefficient 1')


def moment():
    # Matrix-level test with the actual 8-level block and distinct
    # spectator multiplicities, many rotations and a common complex gauge.
    t=np.arange(5)*2*np.pi/5
    T=np.c_[np.ones(5),np.cos(t),np.sin(t)]
    G=T@T.T
    B=np.zeros((8,8));B[:5,5:]=T;B[5:,:5]=T.T
    worst=0;ratios=[];count=0
    for m in [1,2,5,11]:
        for angle in [0,.00001,.02,.22,.66,1.3]:
            d=m*8
            P=[kron(np.diag(np.arange(8)==i),np.eye(m)) for i in range(5)]
            C=kron(B,np.eye(m))+block_diag(*[change(unitary(m),np.diag(rng.normal(size=m))) for _ in range(8)])
            H=unitary(d)
            U=np.linalg.qr(np.eye(d)+angle*H)[0]
            C=change(U,C)
            P=[change(U,a) for a in P]
            E=[np.diag(a.diagonal().real>.5).astype(float) for a in P]
            for S in [P,E]:S.append(np.eye(d)-sum(S))
            gauge=np.diag(np.exp(1j*rng.normal(size=d)))
            err=max(sn(a-b) for a,b in zip(P,E))
            for a,b in zip(P,E):
                assert sn(a-b,8/3)<=sn(a-b)**.75+1e-12
            def aligned(S):
                M=[S[-1]@C@s for s in S[:5]]
                return np.array([change(gauge,a@adj(a)@M[0]/G[i,0]) for i,a in enumerate(M)])
            A,L=aligned(P),aligned(E)
            worst=max(worst,np.max(np.abs(np.einsum('ijk,ljk->il',A.conj(),A)/m-G)))
            for order in [12,24,42,78]:
                for i in range(5):
                    bound=4*sn(C,order)**3*err**(1-6/order)/G[i,0]
                    diff=sn(L[i]-A[i])
                    assert diff<=bound+1e-11
                    if bound>1e-10:ratios.append(diff/bound)
                    count+=1
    assert worst<3e-12
    print('Triple checks',count,'largest actual/bound',max(ratios),'exact Gram residual',worst)
    # A sparse defect saturates interpolation, even for differences of projections.
    for d in [4,16,64]:
        a=np.diag(np.arange(d)==0).astype(float)
        assert abs(sn(a,8/3)-sn(a)**.75)<1e-12
        assert sn(a,8/3)>sn(a)
    for p in (12,24,42,78,246):
        a=1-Rat(6,p)
        assert Rat(1,2)*a+Rat(3,p)==Rat(1,2)
        den=[(3+r*a)/(a*b) for r,b in ((3,Rat(1,4)),(Rat(3,2),Rat(1,8)),(1,Rat(1,8)))]
        print('moment',p,'denominators [direct, colored, all probes]',*[str(d) for d in den])
        if p==24:assert den==[28,44,40]
def arms():
    # Reconstruct interior potentials by tracing the location and the
    # length of each stack, counting after each local rewrite.
    mp.mp.dps=70
    for n in (1,2,3,4,8,16,32,64):
        lengths=[n,0]
        costs=[]
        def append(head):
            costs.append(1+head+sum(0<k<n for k in lengths))
        append(0)
        for j in range(n):
            for arm,inc in [(0,-1),(1,1)]:
                far=lengths[arm]+int(inc>0)
                for _ in range(far):append(1)
                lengths[arm]+=inc
                for _ in range(far):append(1)
                append(0)
        m=len(costs)
        assert m==1+n*(2*n+4) and min(costs)==1 and max(costs)<=4
        ga=mp.mpf(n)**-6
        a=[(1 if i in (0,m-1) else 2)+ga*c for i,c in enumerate(costs)]
        # solve K z=e_1 using L D L^T substitution
        def solve(a):
            d=[a[0]];z=[mp.mpf(1)]
            for x in a[1:]:
                z.append(z[-1]/d[-1]);d.append(x-1/d[-1])
            z[-1]/=d[-1]
            for i in range(m-2,-1,-1):z[i]=(z[i]+z[i+1])/d[i]
            return z
        x=solve(a);y=solve(a[::-1])
        assert mp.almosteq(x[-1],y[-1],abs_eps=mp.mpf('1e-44'))
        assert solve([a[i]+(4-c)*ga for i,c in enumerate(costs)])[-1]<=x[-1]
        assert solve([a[i]+(1-c)*ga for i,c in enumerate(costs)])[-1]>=x[-1]
        s=x[-1]*ga**4
        # Assemble local path Hamiltonian, eliminate all interiors, verify
        # the Schur complement including the absent last edge and both signs.
        if n<=4:
            K=np.diag(np.array(a,float))-np.eye(m,k=1)-np.eye(m,k=-1)
            t=np.arange(5)*2*np.pi/5
            for T in (np.c_[np.ones(5),np.cos(t),np.sin(t)],np.abs(np.c_[np.ones(5),np.cos(t),np.sin(t)])):
                V=np.zeros((8,m*15))
                for i,j in product(range(5),range(3)):
                    off=(3*i+j)*m;V[5+j,off]=1;V[i,off+m-1]=T[i,j]
                M=np.diag([float(2*y[0])]*5+[float(5*x[0])]*3)
                M-=V@np.linalg.solve(kron(np.eye(15),K),V.T)
                B=np.zeros((8,8));B[:5,5:]=T;B[5:,:5]=T.T
                assert np.max(abs(M/float(x[-1])+B))<1e-9
        print('arm length',n,'interior states',m,'scaled coupling',mp.nstr(n**20*s,12))
    assert 1/4+np.log2(12)/5<1
    print('blank-sector exponent in ell',1/4+np.log2(12)/5-1)
if __name__=='__main__':
    slices();moment();arms()


def fixed_witness():
    from scipy.linalg import expm
    t=.1
    u=np.arange(5)*(2*np.pi/5)
    T=np.c_[np.ones(5),np.cos(u),np.sin(u)]
    B=np.zeros((8,8));B[:5,5:]=T;B[5:,:5]=T.T
    V=(expm(t*B)/t)[5:,:5]
    G=V.T@V
    A=np.roll(np.eye(5),1,axis=1)
    J=np.ones((5,5))-2*(A+A.T)
    f=lambda x:np.sinh(x)/x
    a,b=f(t*np.sqrt(5)),f(t*np.sqrt(2.5))
    assert np.allclose(V.T,T*np.array([a,b,b]))
    M=[np.outer(V[:,i],np.eye(5)[i]) for i in range(5)]
    Y=np.stack([(M[i]@M[i].T@M[0]/G[i,0]).flatten() for i in range(5)])
    assert np.max(abs(Y@Y.T-G))<1e-13
    assert G.min()>0 and (J*G).sum()<=5*((20/19)**2-(np.sqrt(5)-1))<0
    print('t=.1 aligned Gram, min entry',G.min(),'Horn pairing',(J*G).sum())
def incidence():
    # Check the actual changed support for every depth-two CNOT circuit
    # on five wires (all orientations) and every X or XX term.
    def layers(S):
        if not S:
            yield ();return
        u=min(S)
        yield from layers(S-{u})
        for v in S-{u}:
            for rest in layers(S-{u,v}):
                for pair in ((u,v),(v,u)):yield (pair,)+rest
    data=list(layers(set(range(5))))
    count=0;best=0
    for a,b in product(data,repeat=2):
        def cone(x,actual):
            for layer in (a,b):
                for u,v in layer:
                    if actual:
                        if x>>u&1:x^=1<<v
                    else:
                        if x&(1<<u|1<<v):x|=1<<u|1<<v
            return x
        R=[cone(1<<j,False) for j in range(5)]
        for mask in range(1,32):
            if mask.bit_count()>2:continue
            change=cone(mask,True)
            cont=sum((change&r)==change for r in R)
            inter=sum(bool(change&r) for r in R)
            assert change and cont<=4 and inter<=4*change.bit_count()<=32
            best=max(best,inter)
            count+=1
    print('CNOT incidences (realizable X and XX terms)',count,'maximum intersections',best)
def vector_test():
    # Saturate the high-moment scaling exponent in three banks with
    # aligned signs and one feature per site. The norm ratio is exact.
    from math import comb
    def rademacher(n):
        return float(sum(comb(n,j)*(2*j-n)**24 for j in range(n+1))/2**n)**(1/24)
    for L in [1,2,4,8,16]:
        N=L*L
        print('rank-one sign tensor, norm24/L',L,rademacher(L*L)*rademacher(N)**2/(L*N))
if __name__=='__main__':
    fixed_witness();incidence();vector_test()

