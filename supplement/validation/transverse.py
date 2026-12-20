"""Discrete, exact consistency checks for the transverse criterion. Python 3 with NumPy.
The proof for arbitrary product axes is analytical. No optimizer is used.
"""
import numpy as np
from itertools import product
from functools import reduce
I=np.eye(2,dtype=int);X=I[::-1];Z=np.diag([1,-1]);Y=1j*X@Z
def tensor(*xs):return reduce(np.kron,xs)
def at(j,B):return tensor(*[B if i==j else I for i in [1,2,3]])
Id=np.eye(8,dtype=int)
F=at(1,X)@at(3,X)
def H(p,frame):
    h,h1,h3,j1,j3,lam=p
    (x1,y1,z1),(x2,y2,z2),(x3,y3,z3)=frame
    A=at(1,z1);B=at(2,z2);C=at(3,z3)
    return (h*B+j1*A@B+j3*C@B+h1*A+h3*C-20*A@C+
          lam*(at(1,x1)+at(1,y1)@at(2,y2))+20*at(3,x3))
def stoquastic(B):
    b=B-np.diag(B.diagonal())
    return not b.imag.any() and b.real.max()<=0
def standard(p):
    h,h1,h3,j1,j3,lam=p
    return [(a,b) for a,b in product([1,-1],repeat=2)
            if max(a*h1,a*h3,b*h,a*b*j1+lam,a*b*j3)<=0]
def cure(p,a,b):
    # Unnormalized Hadamards. Left multiplication by Z sets the sign of X.
    H0=H(p,[(X,Y,Z)]*3)
    P=at(1,Z)@at(3,Z)
    H2=tensor(Id,H0)+tensor(H0,Id)-2*tensor(P,P)
    R=lambda s:(I if s==1 else Z)@(X+Z)
    U=tensor(R(a),R(b),R(a))
    V=tensor(U,U)
    return V@H2@V.T/64
def transverse(p):
    # Signed permutations of the transverse axes, Z'_1=Z'_3=X.
    # The hidden spin must have s2>0, hence Z'_2=X for a Clifford.
    frames=[(U,-1j*X@U,X) for U in [Z,-Z,Y,-Y]]
    for fr in product(frames,repeat=3):
        M=H(p,fr)
        # D commutes with F, and the 23 flip fixes its ratio. Modulo a
        # global phase this leaves two components. For these Pauli frames
        # a nonzero link between them pins the ratio to a fourth root of unity
        # if a cure exists, by the even projection (or it is unconstrained).
        for r in (1,-1,1j,-1j):
            signs=np.array([1,r,-np.sign(p[4])*r,-np.sign(p[4]),
                            r,1,-np.sign(p[4]),-np.sign(p[4])*r])
            if stoquastic(M*signs[:,None]*signs[None,:].conj()):return True
    return False
if __name__=='__main__':
    assert __debug__
    # Units of 1/20. K=mu=1. Coupling is 0.1 in the two-cell test.
    p=(-4,10,6,27,33,20)
    A=cure(p,-1,1)
    assert stoquastic(A)
    print('h=-.2 and lambda=1, off-diagonal values',np.unique((A-np.diag(A.diagonal())).real)/20)
    assert standard(p)==[(-1,1)]
    assert not standard((*p[:-1],60))
    n=ok=0
    for p in product([-4,0,4],[-10,0,10],[-6,0,6],[-27,0,27],[-33,33],[20,27,60]):
        assert abs(p[4])>abs(p[0])+abs(p[3])
        good=standard(p)
        assert bool(good)==transverse(p),p
        for a,b in good:assert stoquastic(cure(p,a,b))
        n+=1;ok+=bool(good)
    print('parameter choices',n,'passing',ok,'all consistent')
