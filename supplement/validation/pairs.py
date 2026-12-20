"""Direct tests on unlike endpoints, including cases requiring opposite signs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from transverse import *
assert __debug__
picks=[]
for p in product([-4,0,4],[-10,0,10],[-6,0,6],[-27,0,27],[-33,33],[20,27,60]):
    if standard(p):picks.append(p)
assert len(picks)==60
P=at(1,Z)@at(3,Z)
R=lambda s:(I if s==1 else Z)@(X+Z)
def make(p):
    a,b=standard(p)[0]
    U=tensor(R(a),R(b),R(a))
    assert np.array_equal(U@P@U.T,8*F)
    return U,H(p,[(X,Y,Z)]*3).real.astype(int)
items=[make(p) for p in picks]
count=0
for U,A in items:
    for V,B in items:
        H2=tensor(A,Id)+tensor(Id,B)-2*tensor(P,P)
        G=tensor(U,V)
        assert stoquastic(G@H2@G.T)
        count+=1
print('ordered heterogeneous tests passed',count)
# Single-cell literal Hadamard check, with J1/J3 = 1/2 and K = fields = 0.
H0=H((0,0,0,10,20,23),[(X,Y,Z)]*3)+20*P
D=np.diag([(-1)**(z+x*(1-y)+y) for x,y,z in product([0,1],repeat=3)])
G=D@at(1,X+Z)
goal=20*at(2,Z)@at(3,Z)+23*at(1,Z)-10*at(1,X)-23*at(1,X)@at(2,X)-20*at(3,X)
assert np.array_equal(G@H0@G.T,2*goal)
print('literal Hadamard identity passed')
