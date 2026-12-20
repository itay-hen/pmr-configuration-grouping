"""Exact occupation-class sums for finite integer matrices. P3 recurrence and obstructions."""
import numpy as np
from collections import defaultdict
def histogram(B, labels, counts, root_color):
    """Sum amplitudes at given cyclic color counts and root color (divided difference omitted)."""
    zero=(0,)*len(counts)
    total=0
    for r,color in enumerate(labels):
        if color!=root_color: continue
        d={(r,counts):1}
        for _ in range(sum(counts)):
            nxt=defaultdict(int)
            for (i,c),w in d.items():
                if not c[labels[i]]:continue
                f=list(c);f[labels[i]]-=1
                for j,v in enumerate(B[i]):
                    if v:nxt[j,tuple(f)]+=w*int(v)
            d=nxt
        total+=d.get((r,zero),0)
    return total
def two_leaf(T,U,k):
    X,Y=T@T.T,U@U.T
    P=[np.eye(len(T),dtype=object)]
    for _ in range(k):
        Q=[np.zeros_like(X) for _ in range(len(P)+1)]
        for i,p in enumerate(P):
            Q[i+1]+=X@p; Q[i]+=Y@p
        P=Q
    return [np.trace(p) for p in P]
def main():
    rng=np.random.default_rng(101)
    count=0
    for _ in range(20):
        T=rng.integers(-3,4,(3,2)).astype(object)
        U=rng.integers(-3,4,(3,3)).astype(object)
        B=np.zeros((8,8),dtype=object)
        B[:3,3:5]=T;B[:3,5:]=U;B+=B.T.copy()
        for k in range(1,7):
            for i,a in enumerate(two_leaf(T,U,k)):
                assert a>=0
                for r,h in enumerate((k,i,k-i)):
                    w=histogram(B,[0]*3+[1]*2+[2]*3,(k,i,k-i),r)
                    assert w*k==a*h
                    count+=1
    print('P3 recurrence and root ratios',count,'checks passed')
    T=np.array([[1,1,1],[0,2,-2]])
    B=np.zeros((5,5),int);B[:2,2:]=T;B+=B.T.copy()
    star=histogram(B,[0,0,1,2,3],(3,1,1,1),0)
    assert star==-18
    B=np.array([[0,1,1,0,0,0],[1,0,0,2,0,0],[1,0,0,0,1,0],[0,2,0,0,0,1],[0,0,1,0,0,-4],[0,0,0,1,-4,0]])
    path=histogram(B,[0,1,1,2,2,3],(1,3,3,1),0)
    assert path==-16
    print('K1,3 central root',star,'P4 left root',path)
    # Fixed full histogram including the extra root. Multiply all edges by 10
    # except at the left endpoint, implementing epsilon=1/10 up to a common factor.
    C=B.copy()
    C[1:,1:]*=10
    full=[2,3,3,1]
    raw=[]
    for root in range(4):
        counts=full.copy()
        counts[root]-=1
        raw.append(histogram(C,[0,1,1,2,2,3],tuple(counts),root))
    assert sum(raw)<0
    print('P4 full multiset contributions at integer scale',raw,'sum',sum(raw))
if __name__=='__main__':main()
