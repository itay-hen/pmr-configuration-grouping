"""Reproduce from the note. Python 3 + NumPy, without manuscript imports."""
import numpy as np
from itertools import combinations,product
from collections import deque
from math import gcd
from functools import reduce
from pathlib import Path
def exact(A,obs,b):
    e,U=np.linalg.eigh(A)
    w=np.exp(b*(e-e[-1]))
    return b*e[-1]+np.log(sum(w)),[(np.sum(U*(O@U),axis=0)@w)/w.sum() for O in obs]
def test_fock(k):
    # Projection onto all five cell charges, including the central charge.
    basis=list(combinations(range(6),k)); n=len(basis)
    labels=[(r[0],r[1],r[2]+r[3],r[4],r[5]) for r in [tuple(int(i in s) for i in range(6)) for s in basis]]
    groups={l:np.where([b==l for b in labels])[0] for l in labels}
    B=np.zeros((n,n),dtype=np.int64)
    for a,b,t in [(0,1,5),(1,2,5),(2,4,3),(3,4,4),(4,5,5)]:
        for i,s in enumerate(basis):
            if a in s and b not in s:
                j=basis.index(tuple(sorted(set(s)-{a}|{b})))
                B[j,i]=B[i,j]=t*(-1)**sum(a<j<b for j in s)
    rays=0
    trans={x:[(y,B[np.ix_(groups[y],groups[x])]) for y in groups if B[np.ix_(groups[y],groups[x])].any()] for x in groups}
    for r in groups:
        todo=deque([(r,np.eye(len(groups[r]),dtype=np.int64),0)])
        seen=set()
        while todo:
            x,M,d=todo.popleft()
            if x==r and np.trace(M)<0:
                print(k,'particles, negative return of length',d);return False
            key=(x,tuple(M.ravel()))
            if key in seen:continue
            seen.add(key);rays+=1
            for y,T in trans[x]:
                H=T@M
                if H.any():
                    H=H//reduce(gcd,H.ravel())
                    assert abs(H).max()<10000
                    todo.append((y,H,d+1))
    print(k,'particles, positive, stored signed primitive matrices',rays)
    return True
assert test_fock(2) and not test_fock(3)
I=np.eye(2);X=I[::-1];Z=np.diag([1.,-1.]);Y=1j*X@Z
def kron(*args):return reduce(np.kron,args)
def op(n,m):return kron(*(m.get(i,I) for i in range(n)))
B=0
for i,(w,x) in enumerate(zip([1,.8,1.1,.9],[X,Y,X,Y])):
    B=B+w*op(5,{i:x,i+1:x}).real
P=op(5,{1:Z,3:Z});O=op(5,{1:Y,2:Y}).real
L,m=exact(B-.6*P,[O],8)
La,_=exact(abs(B)-.6*P,[],8)
r=np.exp(L-La)
print('compass 1 cell logZ, YY, sign',L,m,r,'upper base',r*np.exp(.32),'N32 upper',(r*np.exp(.32))**32)
q=np.loadtxt(Path(__file__).with_name('replicas.txt'),skiprows=1)
for n in (2,4,16,32):
    sub=q[q[:,0]==n,2:]
    print(n,'YY, parity pair, acceptance',sub.mean(0),'+/-',sub.std(0,ddof=1)/np.sqrt(len(sub)))
    if n>4:continue
    if n==2:
        E=np.eye(32)
        M=B-.6*P
        A=np.kron(M,E)+np.kron(E,M)+.02*np.kron(P,P)
        print('full two-cell reference',exact(A,[np.kron(O,E),np.kron(P,P)],8))
    # Sum over static doublet sectors, diagonalizing 2^n by 2^n matrices.
    def logZ(J,g):
        s=1+J**2+1.21+.81;u=1.21+.81+J**2*.81
        A0=sum(g*op(n,{i:Z,i+1:Z}) for i in range(n-1))-sum(.6*op(n,{i:Z}) for i in range(n))
        total=0
        for sig in product([-1,1],repeat=n):
            A=A0+sum(np.sqrt(s+2*r*np.sqrt(u))*op(n,{i:X}) for i,r in enumerate(sig))
            total+=np.exp(8*np.linalg.eigvalsh(A)).sum()
        return np.log(total)+n*np.log(8)
    delta=1e-5
    print('sector logZ, YY, parity pair',logZ(.8,.02),(logZ(.8+delta,.02)-logZ(.8-delta,.02))/(16*n*delta),
          (logZ(.8,.02+delta)-logZ(.8,.02-delta))/(16*(n-1)*delta))
# Paper V, two-site example
v=np.eye(5)[0];w=np.array([0,.5,.5,.5,.5])
R=np.eye(5)-.4*(np.outer(v,v)+np.outer(w,w))+.8*(np.outer(w,v)-np.outer(v,w))
I=np.eye(5);D=np.zeros_like(I)
B=np.block([[D,I,R],[I,D,I],[R.T,I,D]])
K=np.kron(B,np.eye(15))+np.kron(np.eye(15),B)
P=np.diag(np.repeat([-1,0,1],5)); T=np.kron(P,P)
for b in [8,16]:
    l,m=exact(K+.06*T,[T,b*K],b);a,_=exact(abs(K)+.06*T,[],b)
    print('V beta',b,'phase, pair and jump count',np.exp(l-a),m)
series=[q[q[:,0]==4]]
for file in ['four_check.txt','four_confirm.txt']:
    series.append(np.loadtxt(Path(__file__).with_name(file),skiprows=1))
for a in [*series,np.vstack(series)]:
    print('N=4, replicas',len(a),'mean',a[:,2:].mean(0),'SE',a[:,2:].std(0,ddof=1)/np.sqrt(len(a)))
