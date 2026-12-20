"""Independent finite checks of the revised PMR trilogy. Python 3, NumPy, SciPy.
Run with assertions enabled. No imports from manuscript scripts."""
from collections import Counter, defaultdict
from itertools import product, combinations
import math
import numpy as np
from scipy.linalg import expm
from scipy.integrate import quad_vec

def layers(v):
    if not v:
        yield ()
        return
    a,*rest=v
    yield from layers(rest)
    for b in rest:
        for t in layers([c for c in rest if c!=b]):
            yield ((a,b),)+t
def cones():
    lay=list(layers(range(6)))
    assert len(lay)==76
    bad=0
    for l1,l2 in product(lay,repeat=2):
        R=[1<<i for i in range(6)]
        for l in (l1,l2):
            for a,b in l:
                m=(1<<a)|(1<<b)
                R=[r|m if r&m else r for r in R]
        for d in range(1,64):
            hit=sum(bool(d&r) for r in R)
            inside=sum(d&r==d for r in R)
            bad+=hit>4
            assert inside<=4 and hit<=4*d.bit_count()
    assert bad>0
    print("six-wire support tests",63*len(lay)**2,"intersections exceeding L (support only)",bad)
def pentagon():
    theta=2*np.pi*np.arange(5)/5
    c=np.cos(np.pi/5)
    for a in [1,1.12,math.sqrt(2)*c,1.2]:
        T=np.array([a*np.ones(5),np.cos(theta),np.sin(theta)]).T
        G=T@T.T
        J=np.ones((5,5))-2*(np.roll(np.eye(5),1,0)+np.roll(np.eye(5),-1,0))
        margin=(J*G).sum()
        assert abs(margin-5*(a*a-(math.sqrt(5)-1)))<1e-12
        assert G.min()>0
        if a>=math.sqrt(2)*c:
            W=(a+math.sqrt(2)*np.cos(theta[:,None]-theta))/math.sqrt(5)
            assert W.min()>-1e-14 and np.allclose(W@W.T,G)
        print("uniform channel, minimum G, Horn pairing",a,G.min(),margin)
    for h in [2*math.sqrt(8)*.04,4*.04]:
        print("analytic per-block upper bound",8*math.exp(6*(math.sqrt(5)-3.0017+h)))
    # A pure diagonal gauge can make a two-site amplitude imaginary.
    sig=np.array([[0,1],[1,0]])
    d=np.diag([1,1j])
    assert abs((d@sig@d.conj().T)[0,1].real)<1e-14
def block_controls():
    rng=np.random.default_rng(43023)
    maxres=0
    for t in range(32):
        q=t%4+1
        r=1+(t//4)%3
        E=rng.integers(0,3,(q+1,r))*.35
        E[-1]=E[0]
        K=rng.normal(size=(q,r,r))+1j*rng.normal(size=(q,r,r))
        K/=max(1,max(np.linalg.norm(a,np.inf) for a in K))
        C=np.diag(E.ravel()).astype(complex)
        for j in range(q):C[(j+1)*r:(j+2)*r,j*r:(j+1)*r]=K[j]
        Y=expm(-C)[-r:,:r]*math.factorial(q)
        X=np.zeros((r,r),complex)
        for x in product(range(r),repeat=q+1):
            # Evaluate the scalar simplex kernel by a convergent homogeneous polynomial series.
            c=1-E[range(q+1),x]
            h=np.zeros(44);h[0]=1
            for v in c:
                for u in range(1,len(h)):h[u]+=v*h[u-1]
            z=sum(a*math.factorial(q)/math.factorial(q+k) for k,a in enumerate(h))*math.exp(-1)
            X[x[-1],x[0]]+=z*np.prod([-K[i,x[i+1],x[i]] for i in range(q)])
        maxres=max(maxres,np.linalg.norm(X-Y,np.inf))
        assert np.linalg.norm(Y,np.inf)<=1+2e-12
    assert maxres<1e-12
    print("32 complex block cases, max matrix infinity discrepancy", maxres)
    X=np.array([[0.,1.],[1.,0.]])
    Z=np.diag([1.,-1.]); M=(Z+X)/np.sqrt(2);N=(Z-X)/np.sqrt(2)
    n=0
    for perp,t,ratio,f in product([False,True],[.05,.5,1.5,3],[1,1.05,1.4],[.01,.26,.77,1]):
        G=ratio*(1+np.sqrt(2) if perp else 1)
        a=M if perp else -N
        v,_=quad_vec(lambda x:expm((t-x)*G*a)@expm(x*N),0,t*f)
        assert v.min()>-2e-11
        n+=1
    print("pair primitives",n)
    v,_=quad_vec(lambda x:expm((10-x)*2*M)@expm(x*N),0,10)
    assert v[0,1]<0 and v[1,1]<0
    print("outside lemma G=2, epsilon=1, T=10 negative entries",v[0,1],v[1,1])
def hop(x,i,j):
    if not (x>>i&1) or (x>>j&1):return None,0
    return x^(1<<i)^(1<<j),(-1)**sum(x>>k&1 for k in range(min(i,j)+1,max(i,j)))
def split():
    # Modes 0=A, 1,2=center, 3=B. Sum from the microscopic occupation graph.
    paths=Counter()
    def loop(q,x,root,t,u):
        if q==4:
            if x==root:paths[(t,u)]+=1
            return
        for k in (1,2):
            i,j=[(0,k),(k,0),(k,3),(3,k)][q]
            y,s=hop(x,i,j)
            if s:loop(q+1,y,root,t+((y>>1)&1),u*s*(3-k if q>=2 else 1))
    for x in (3,5):loop(0,x,x,(x>>1)&1,1)
    assert paths==Counter([(4,4),(3,-2),(2,-2),(1,1)])
    def value(z):
        return sum(u*expm(np.diag([-z]*t+[0.]*(5-t))+np.eye(5,k=1))[0,4]*n for (t,u),n in paths.items())
    assert abs(value(2)-(13-97*np.exp(-2))/48)<1e-13
    print("four-hop charge weight at beta=1, splitting 0,2,6",*[value(z) for z in (0,2,6)])
def ring():
    # Count signs and integer displacements directly at a fixed microscopic root.
    for L in (4,6,8,10):
        m=L//2;nt=0
        for d in range(1,m+1):
            root=1+(1<<d)
            paths=Counter({(root,(d,),0,1):1})
            for q in range(1,11):
                new=Counter()
                for (x,w,z,s),b in paths.items():
                    for i in range(L):
                        if not x>>i&1: continue
                        for k in (-1,1):
                            y,a=hop(x,i,(i+k)%L)
                            if not a: continue
                            u,v=[j for j in range(L) if y>>j&1]
                            new[y,w+(min(v-u,L-v+u),),z+k,s*a]+=b
                paths=new
                if q%2:continue
                groups=defaultdict(Counter)
                for (x,w,z,s),b in paths.items():
                    if x==root:groups[w][z//L,s]+=b
                for w,cnt in groups.items():
                    if L==6 and w==(1,2,3,2,3,2,1):print("six-site ring (winding, sign): multiplicity",dict(cnt))
                    r=w[:-1].count(m)
                    for phi in (0,.83,np.pi):
                        got=sum(s*b*np.exp(1j*k*phi) for (k,s),b in cnt.items())
                        want=2**r/(L if d<m else m)*sum((2*np.cos((phi-np.pi*k)/L))**q for k in range(L) if r==0 or k%2)
                        assert abs(got-want)<3e-9 and want>=0
                        nt+=1
        print("ring",L,"root, word and flux comparisons",nt)
def compass():
    def gen(v):
        if sum(v)==0:yield ()
        for i in range(4):
            if v[i]:
                y=v.copy(); y[i]-=1
                for w in gen(y):yield (i,)+w
    counts=Counter()
    for w in gen([2]*4):
        x=0;s=1
        for j in w:
            if j%2:s*=-(-1)**((x>>j&1)+(x>>(j+1)&1))
            x^=3<<j
        assert not x
        counts[s]+=1
    assert counts=={1:1360,-1:1160}
    print("compass order eight",counts)
    # Sign reversal of a triangular histogram for pi/3 versus 2pi/3.
    for phi in (np.pi/3,2*np.pi/3):
        B=np.array([[0,1,np.exp(-1j*phi)],[1,0,1],[np.exp(1j*phi),1,0]])
        assert abs(np.linalg.matrix_power(B,3)[0,0]-2*np.cos(phi))<1e-12
    # Signed ring of two equal paths through hidden levels.
    for eta in [0,.25,1.]:
        R=np.array([[1,eta],[-eta,1]])
        assert np.allclose(R@R.T,(1+eta**2)*np.eye(2))
    print("flux triangle and spin-flip tunnel checks passed")
if __name__=="__main__":
    cones();pentagon();block_controls();split();ring();compass()

