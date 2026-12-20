"""Direct symbolic verification of the product rotation and conditional phase."""
import sympy as s
from itertools import product
I=s.eye(2)
X=s.Matrix([[0,1],[1,0]])
Z=s.diag(1,-1)
Y=s.I*X*Z
K=s.kronecker_product
P=K(Z,I,Z)
F=K(X,I,I)
G=K(Y,Y,I)
D=s.diag(*[(-1)**(b3+b1*(1-b2)) for b1,b2,b3 in product([0,1],repeat=3)])
def check(lam):
    H=(K(I,Z,I)/5+27*K(Z,Z,I)/20+33*K(I,Z,Z)/20+K(Z,I,I)/2+3*K(I,I,Z)/10
       -P+lam*(F+G)+K(I,I,X))
    sine=2*lam/s.sqrt(4*lam**2+1)
    cosine=-1/s.sqrt(4*lam**2+1)
    a=s.sqrt((1+cosine)/2)
    b=sine/(2*a)
    U=K(s.Matrix([[a,-b],[b,a]]),I,I)
    A=(D*U*H*U.T*D).applyfunc(s.simplify)
    assert (U.T*U-s.eye(8)).applyfunc(s.simplify).is_zero_matrix
    values={A[i,j] for i in range(8) for j in range(i)}
    assert values=={s.S.Zero,-lam,-1,-7*sine/20,-47*sine/20}
    print("lambda",lam,"off-diagonals",sorted(values))
    return A,(D*U*P*U.T*D).applyfunc(s.simplify)
check(1)
A,Q=check(3)
B=K(A,s.eye(8))+K(s.eye(8),A)-K(Q,Q)/50
# Flip spin 1 in cell u, then cell v, then both back.
v=[1,33,37,1]
edges=[s.simplify(B[i,j]) for i,j in zip(v,v[1:])]
print("triangle",v,edges,"product of minus H",s.simplify(-s.prod(edges)))
assert s.simplify(-s.prod(edges))<0
