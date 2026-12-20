"""Check charge-preserving orthants by positive integer column scaling of orthogonal frames. Verify acute generators and every directed two-particle transport on split trees.
Integers, zero-based port numbers. Uses deterministic small entries fitting int64."""
from itertools import product,combinations
import numpy as np
from collections import defaultdict
def verify(runs,mask):
    # runs encode numbers of consecutive adjacencies assigned to each spine vertex
    m=sum(runs)+1
    local=defaultdict(list)
    loc=[x for x,k in enumerate(runs) for _ in range(k)]
    for e in range(m):
        for x in set(loc[max(0,e-1):e+1]):local[x].append(e)
    for i in range(m):
        if sum(i in l for l in local.values())<2:local[len(local)].append(i)
    g={x:{} for x in local}
    for i in range(m):
        x,y=[x for x in local if i in local[x]]
        g[x][y]=g[y][x]=i
    # Coordinates need only give the correct order
    p={x:3*L[0]+int(len(L)>1) for x,L in local.items()}
    U={};D={}
    for x,L in local.items():
        d=len(L)-int(len(L)>1 and mask>>x&1)
        D[x]=d
        for a,i in enumerate(L):
            U[x,i]=np.array([(j==a)*(1+i%3)+(j==a-1)*(1+(i+1)%2) for j in range(d)],dtype=np.int64)
    branch={}
    for x in g:
        for y,e in g[x].items():
            todo=[(x,y)]
            while todo:
                a,b=todo.pop();branch[x,b]=e
                todo.extend((b,c) for c in g[b] if c!=a)
    basis={};cones={};port={};K={};count=0
    for x,y in branch:
        j=branch[x,y];L=local[x];d=D[x]
        s=1 if p[x]<p[y] else -1
        M=np.zeros((d*(d-1)//2,d),np.int64)
        for a,(i,l) in enumerate(combinations(range(d),2)):
            M[a,i]=s*U[x,j][l];M[a,l]=-s*U[x,j][i]
        W=[r for r in M]
        for i in L:
            if i==j and i not in (L[0],L[-1]):continue
            t=1 if i==j else s*(1 if i<j else -1)
            port[x,y,i]=t
            W.append(t*U[x,i])
        C=np.stack(W,axis=1)
        assert (C.T@C>=0).all() and (M@C>=0).all()
        assert np.linalg.matrix_rank(C.astype(float))==d
        Q=np.eye(d,dtype=np.int64)
        if len(L)>1 and j==L[-1] and d==len(L):
            a,b=U[x,j][-2:]
            Q[-2:,-2:]=[[b,a],[-a,b]]
        elif L[0]<j<L[-1]:
            assert s==1
            Q[L.index(j):,L.index(j):]*=-1
        assert np.array_equal(Q.T@Q,np.diag(np.diag(Q.T@Q))) and (np.diag(Q.T@Q)>0).all()
        assert (Q.T@C>=0).all() and (M@Q>=0).all()
        basis[x,y]=Q
        cones[x,y]=C;K[x,y]=M
    for x,y in branch:
        for z,i in g[x].items():
            count+=1
            if z==y:
                assert (K[y,x]@cones[y,x]>=0).all()
                if D[y]>1:
                    assert (basis[x,y].T@U[x,i]>=0).all()
                continue
            parity=-1 if (p[x]-p[y])*(p[z]-p[y])<0 else 1
            assert parity==port[x,y,i]*port[z,y,i]
            assert np.array_equal(cones[y,x],cones[y,z])
            assert np.array_equal(basis[y,x],basis[y,z])
            assert (parity*np.outer(basis[z,y].T@U[z,i],basis[x,y].T@U[x,i])>=0).all()
    return count
def check():
    n=0;steps=0
    for a in range(1,7):
        for cut in product([0,1],repeat=a-1):
            r=[1]
            for b in cut:
                if b:r.append(1)
                else:r[-1]+=1
            for mask in range(2**len(r)):
                steps+=verify(r,mask);n+=1
    print(n,'split tree and rank patterns;',steps,'ordered particle moves tested')
if __name__=='__main__':check()
