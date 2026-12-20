"""Finite tests of the positive-class theory. Python 3.10+, NumPy and SciPy."""
from collections import defaultdict,Counter
import numpy as np
from itertools import permutations,product
from math import sqrt,cos,sin,pi
from scipy.linalg import solve_banded
def cycles(B,S):
    i,*others=sorted(S); ans=0j
    for mid in permutations(others):
        word=(i,)+mid+(i,)
        w=1.
        for a,b in zip(word,word[1:]): w*=B[a,b]
        ans+=w
    return ans
def heapkey(word):
    stack=[]; last={}; pieces=[]; oriented=[]
    for u in word:
        if u not in stack: stack.append(u); continue
        j=stack.index(u)
        piece=tuple(sorted(stack[j:]))
        level=1+max(last.get(i,0) for i in piece)
        pieces.append((level,piece))
        oriented.append((level,tuple(stack[j:])))
        for i in piece: last[i]=level
        stack=stack[:j+1]
    # Reinsert from maximal to minimal, resolving ties lexicographically.
    out=(word[0],)
    for _,cycle in sorted(oriented,reverse=True):
        i=next(i for i,v in enumerate(out) if v in cycle)
        j=cycle.index(out[i])
        out=out[:i]+cycle[j:]+cycle[:j]+out[i:]
    assert out==word
    return word[0],tuple(sorted(pieces))
def heaptest():
    t=pi/3
    B=np.ones((4,4),complex)-np.eye(4)
    B[1,2]=np.exp(1j*t); B[2,1]=B[1,2].conjugate()
    B[2,3]=np.exp(1j*t); B[3,2]=B[2,3].conjugate()
    B[1,3]=np.exp(1j*t); B[3,1]=B[1,3].conjugate()
    # Triangle excluding 0 also has flux t. One square has flux 2t.
    rng=np.random.default_rng(240)
    for graph in range(2):
        if graph:
            C=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
            B=np.triu(C,1)+np.triu(C,1).conj().T
        weights=defaultdict(complex); counts=Counter()
        def dfs(word,w):
            if len(word)>1 and word[0]==word[-1]:
                key=heapkey(word); weights[key]+=w;counts[key]+=1
            if len(word)<=9:
                for y in range(4):
                    if y!=word[-1]: dfs(word+(y,),w*B[word[-1],y])
        for root in range(4): dfs((root,),1)
        err=0.
        for key,w in weights.items():
            expect=1.; howmany=1
            for level,S in key[1]:
                expect*=cycles(B,S)
                howmany*=len(list(permutations(S[1:])))
            assert counts[key]==howmany
            err=max(err,abs(w-expect)/max(1.,abs(expect)))
        assert err<1e-10
        print('heap test graph',graph,'walks',sum(counts.values()),'classes',len(counts),'largest scaled error',err,'min real',min(w.real for w in weights.values()))
        if graph==0:
            print('K4 full cycle sum',cycles(B,[0,1,2,3]),'offending orientation real',np.real(B[0,1]*B[1,2]*B[2,3]*B[3,0]))
            assert min(w.real for w in weights.values())>=-1e-10
def reductiontest():
    # Integer doubly stochastic examples with common denominator 7.
    # Work in integer arithmetic throughout. Multiply every letter by 7.
    rng=np.random.default_rng(988)
    a=[]
    for i in range(6):
        P=sum(np.eye(7,dtype=int)[rng.permutation(7)] for _ in range(7))
        F=np.zeros((10,10),dtype=object)
        F[:7,:7]=P; F[7,7]=7; F[8:,8:]=np.array([[7,7],[0,7]])
        a.append(F)
    p=np.array([1,4,0,0,0,2,0],dtype=object)
    l=np.r_[p,[1,0,7]].astype(object); r=np.array([-1,0,0,0,0,0,0,1,1,0],dtype=object)
    stats=Counter()
    for k in range(5):
        for w in product(range(12),repeat=k):
            W=np.eye(10,dtype=object)
            for j in w: W=W@(a[j] if j<6 else a[j-6].T)
            assert l@W@l>=0 and r@W@r>=0 and np.trace(W)>=0
            if any(j>=6 for j in w):
                assert l@W@r>=0; stats['guarded']+=1
            else:
                assert l@W@r==7**k-(p@W[:7,:7])[0]
                stats['forward']+=1; stats['negative']+=int(l@W@r<0)
    print('rational reduction checks',dict(stats))
def lattice():
    t=np.arange(5)*2*np.pi/5
    T=np.c_[np.ones(5),np.cos(t),np.sin(t)]
    G=T@T.T; C=np.roll(np.eye(5),1,0); W=np.ones((5,5))-2*(C+C.T)
    print('Gram witness',np.sum(W*G))
    # every valid route has a pop and a push for each bit.
    # Each item lists (occupancies, presence of head). Count domain walls.
    for n in (2,3,4,8,16,32):
        interior=[]
        def wall(q): return int(0<q<n)
        for j in range(n):
            q=n-j
            interior.append(1+wall(q)+wall(j))
            interior.extend([2+wall(q)+wall(j)]*q)
            interior.extend([2+wall(q-1)+wall(j)]*q)
            interior.append(1+wall(q-1)+wall(j))
            interior.extend([2+wall(q-1)+wall(j)]*(j+1))
            interior.extend([2+wall(q-1)+wall(j+1)]*(j+1))
        interior.append(1)
        m=len(interior); assert m==2*n*n+4*n+1
        gamma=n**-6; eps=n**-12
        band=np.zeros((3,m));band[1]=2+gamma*np.array(interior);band[1,[0,-1]]-=1
        band[0,1:]=-1;band[2,:-1]=-1
        K=solve_banded((1,1),band,np.eye(m)[:,[0,-1]])
        s=eps**2*K[-1,0]
        schur=np.zeros((8,8))
        for i in range(5):
            for a in range(3):
                V=np.zeros((8,2)); V[5+a,0]=1; V[i,1]=T[i,a]
                schur+=eps**2*V@K[[0,-1]]@V.T
        schur-=np.diag([2*eps**2*K[-1,1]]*5+[5*eps**2*K[0,0]]*3)
        B=np.block([[np.zeros((5,5)),T],[T.T,np.zeros((3,3))]])
        assert K[-1,0]>0
        assert np.max(abs(schur/s-B))<1.e-10
        print('n',n,'interiors',m,'scale*n^20',s*n**20,'scaled Schur error',np.max(abs(schur/s-B)))
if __name__=='__main__':
    heaptest(); reductiontest(); lattice()
