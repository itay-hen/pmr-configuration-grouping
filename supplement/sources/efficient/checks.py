"""Finite reproducible checks of walk sampling formulae. Python 3, NumPy, SciPy."""
import numpy as np
from itertools import product
from scipy.linalg import expm, eigvalsh
from math import factorial, tanh, sqrt, log, exp
from collections import defaultdict
v=np.eye(5)[0]
w=np.array([0,.5,.5,.5,.5])
R=10*np.eye(5,dtype=int)-np.rint(4*(np.outer(v,v)+np.outer(w,w))).astype(int)+np.rint(8*(np.outer(w,v)-np.outer(v,w))).astype(int)
assert np.array_equal(R@R.T,100*np.eye(5))
A=np.zeros((15,15),int)
for a,b,E in [(0,1,10*np.eye(5)),(1,2,10*np.eye(5)),(2,0,R)]:
    A[a*5:a*5+5,b*5:b*5+5]=E
A+=A.T.copy()
def check_words():
    stats=0; prefix=defaultdict(int); totals=defaultdict(int)
    alpha=np.arccos(.6)
    M=np.array([[A[5*a:5*a+5,5*b:5*b+5].astype(object) for b in range(3)] for a in range(3)])
    for k in range(1,11):
        def visit(x,W,z):
            nonlocal stats
            if len(x)==k+1:
                if x[-1]!=x[0]:return
                t=np.trace(W)
                assert abs(t/10**k-3-2*np.cos(z*alpha))<1.e-12
                assert t>=10**k
                stats+=1
                for j in range(1,len(x)+1):prefix[k,x[:j]]+=t
                return
            for b in range(3):
                if x[-1]!=b:visit(x+(b,),W@M[x[-1],b],z+int((x[-1],b)==(2,0))-int((x[-1],b)==(0,2)))
        for a in range(3):visit((a,),np.eye(5,dtype=object),0)
    powers=[np.linalg.matrix_power(A.astype(object),k) for k in range(11)]
    for (k,x),t in prefix.items():
        W=np.eye(5,dtype=object)
        for a,b in zip(x,x[1:]):W=W@M[a,b]
        a,b=x[-1],x[0]
        assert np.trace(W@powers[k+1-len(x)][a*5:a*5+5,b*5:b*5+5])==t
    print('closed words and nonempty prefix cylinders',stats,len(prefix))
def check_intervals():
    # Two noncommuting interval factors with dummy jumps, common scale ten per letter.
    F=[A+np.diag(np.repeat(d,5)) for d in [(3,0,1),(0,8,4)]]
    masks=[np.diag(np.repeat(np.eye(3,dtype=int)[i],5)).astype(object) for i in range(3)]
    ans=0; total=0; seq=0
    for r in range(3):
        for x in product(range(3),repeat=5):
            W=masks[r]
            for j,b in enumerate(x):W=W@F[int(j>=2)]@masks[b]
            t=np.trace(W)
            assert t>=0
            total+=t;seq+=1
    assert total==np.trace(np.linalg.matrix_power(F[0].astype(object),2)@np.linalg.matrix_power(F[1].astype(object),3))
    print('two interval words and total numerator',seq,total)
def covariance_test():
    rng=np.random.default_rng(81);records=[]
    for q in (2,3,15):
        high=-1.; flat=-1.
        dim=min(3,q)
        B=A/10 if q==15 else np.ones((q,q))-np.eye(q)
        for beta in (.5,2.,8.):
            r=10;d=beta/r
            U=expm(B*d)
            for m in range(21):
                fields=rng.normal(size=(r,dim))*2 if m else np.zeros((r,dim))
                ft=np.repeat(np.linspace(-1,1,dim),q//dim)
                L=[np.exp(np.repeat(row-row.max(),q//dim))[:,None]*U for row in fields]
                def tr(i=-1,j=-1):
                    P=np.eye(q)
                    for u,T in enumerate(L):
                        if u==i:P*=ft
                        if u==j:P*=ft
                        P=P@T
                    return np.trace(P)
                z=tr()
                mean=np.array([tr(i)/z for i in range(r)])
                C=np.array([[tr(i,j)/z for i in range(r)] for j in range(r)])-np.outer(mean,mean)
                # Geometric series for the circular grid. Scalar field h=1.
                bound=d/tanh(d)*tanh(beta)*(5 if q==15 else 1)
                ratio=d*eigvalsh(C)[-1]/bound
                assert -1.e-10<=ratio<=1+1.e-9
                if not m and q==2: assert abs(ratio-1)<1.e-10
                if not m:flat=max(flat,ratio)
                else:high=max(high,ratio)
                records.append(ratio)
        print('dimension',q,'max ratios zero,random',flat,high)
    print('grid covariance cases',len(records))
def sign_test():
    B=A/10
    mu=(.9+sqrt(.73));gap=(mu+sqrt(mu**2+8))/2-2
    assert abs(eigvalsh(abs(B))[-1]-2-gap)<1.e-10
    print('gap',gap)
    D=np.diag(np.repeat([-1,0,1],5))
    def lz(H,b):
        v=eigvalsh(H)
        return b*v[-1]+log(np.sum(np.exp(b*(v-v[-1]))))
    for n in (1,2):
        def gen(T):
            if n==1:return T
            return np.kron(T,np.eye(15))+np.kron(np.eye(15),T)+.06*np.kron(D,D)
        for b in (2,8,16):
            raw=exp(lz(gen(B),b)-lz(gen(abs(B)),b))
            bound=(15*exp(-b*(gap-.06)))**n
            assert raw<=min(1,bound)+1.e-10
            print('sites',n,'beta',b,'raw',raw,'upper',min(1,bound))
if __name__=='__main__':
    check_words(); check_intervals();covariance_test();sign_test()
