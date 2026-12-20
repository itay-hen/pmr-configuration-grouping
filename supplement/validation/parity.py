"""Exact parity obstruction in original qubit coordinates, independent of frame."""
from sympy import Matrix, eye, diag, sqrt, kronecker_product as k, Rational as Q,simplify
I=eye(2);E=eye(8);X=Matrix([[0,1],[1,0]]);Z=diag(1,-1);Y=Matrix([[0,-1],[1,0]])
a=k(Z,I,I);c=k(I,I,Z);d=k(I,Z,I)
S=[0,2,5,7];W=[1,3,4,6]
for l in [1,3]:
    H=(4*E+27*a+33*c)*d/20+a/2+3*c/10-a*c+l*(k(X,I,I)-k(Y,Y,I))+k(I,I,X)
    C=-H.extract(S,S);D=-H.extract(W,W);B=-H.extract(S,W)
    i=max(range(4),key=lambda t:C[t,t]);j=max(range(4),key=lambda t:D[t,t])
    assert (S[i],W[j])==(5,6)
    p=sqrt(2)*l+1;n=sqrt(2)*l-1
    A=((B*B.T-n**2*eye(4))/(p**2-n**2)).applyfunc(simplify)
    R=((B.T*B-n**2*eye(4))/(p**2-n**2)).applyfunc(simplify)
    J=(A*B/p).applyfunc(simplify)
    assert (J*J.T-A).applyfunc(simplify).is_zero_matrix and (J.T*J-R).applyfunc(simplify).is_zero_matrix
    u=simplify((A*C*J)[i,j]);v=simplify((J*D*R)[i,j])
    print(l, C.diagonal(),D.diagonal(),J[i,j],u,v,simplify(u*v))
    assert J[i,j]==0 and simplify(u*v)==-Q(1,50)
