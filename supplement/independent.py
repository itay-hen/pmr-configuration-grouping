"""New adversarial checks. Python 3 + mpmath, without input files."""
from itertools import product
from fractions import Fraction as F
from mpmath import mp
mp.dps=60
def cones():
    # qubit s and one qubit on each of a,b,c,d,e (others spectator)
    layers=[[('s','a'),('b','c'),('d','e')],[('s','c'),('a','e')]]
    def propagate(S,cycle):
        S=set(S)
        for layer in layers:
            for x,y in layer:
                if cycle:
                    if S.intersection([x,y]): S.update([x,y])
                elif x in S: S.symmetric_difference_update([y])
        return S
    R=[propagate(s,True) for s in 'abcde']
    delta=propagate('s',False)
    assert delta==set('sace')
    hit=sum(bool(delta&T) for T in R)
    assert hit==5
    print('L = 4. Applied to X_s. Changed sites',sorted(delta),'intersections',hit)
    for bits in product((0,1),repeat=6):
        C={x for x,b in zip('sabcde',bits) if b}
        if C:
            assert sum(C<=r for r in R)<=4
            assert sum(bool(r&C) for r in R)<=4*len(C)
def witness():
    T=mp.matrix([[1,mp.cos(2*mp.pi*i/5),mp.sin(2*mp.pi*i/5)] for i in range(5)])
    G=T*T.T
    w=sum((-1 if (i-j)%5 in [1,4] else 1)*G[i,j] for i in range(5) for j in range(5))
    assert mp.almosteq(w,5*(2-mp.sqrt(5)))
    t=T.apply(abs)
    norm=mp.sqrt(mp.eigsy(t.T*t,eigvals_only=True)[2])
    print('pairing, max-entry margin, absolute T operator norm',*[mp.nstr(x,14) for x in [w,-w/25,norm]])
    for v in [2*mp.sqrt(8),4]:
        print('per block upper bound',mp.nstr(8*mp.exp(6*(mp.sqrt(5)-norm+v/25)),14))
    for n in [2,4,8,16,32,64]:
        # Reconstruct path penalties from stack lengths and head status.
        def cost(a,b,tag):
            return 1+tag+int(0<a<n)+int(0<b<n)
        c=[cost(n,0,0)]
        for j in range(n):
            a,b=n-j,j
            c += [cost(a,b,1)]*a + [cost(a-1,b,1)]*a + [cost(a-1,b,0)]
            c += [cost(a-1,b,1)]*(b+1) + [cost(a-1,b+1,1)]*(b+1) + [cost(a-1,b+1,0)]
        m=len(c)
        assert m==1+n*(2*n+4) and c==c[::-1] and min(c)==1 and max(c)<=4
        # continuants: end-to-end inverse = 1/determinant
        gamma=mp.mpf(n)**(-6)
        def det(k,pot=True):
            prev,now=0,1
            for i in range(k):
                d=1+int(0<i<m-1)+gamma*c[i]
                prev,now=now,d*now-prev
            return now
        den=det(m)
        s=mp.mpf(n)**(-24)/den
        k11=det(m-1)/den
        assert 0<s and k11>=1/den
        # Eliminate the 15 path interiors in scaled units, accumulating
        # their contributions on the eight endpoints, with both sign choices.
        for matrix in (T,t):
            out=mp.zeros(8)
            for i,j in product(range(5),range(3)):
                out[i,i]-=matrix[i,j]**2*k11*den
                out[5+j,5+j]-=k11*den
                out[i,5+j]-=matrix[i,j]
                out[5+j,i]-=matrix[i,j]
            for i in range(8): out[i,i]+=(2 if i<5 else 5)*k11*den
            assert mp.norm(out[:5,5:]+matrix)<mp.mpf('1e-45')
            assert mp.norm(out[:5,:5])+mp.norm(out[5:,5:])<mp.mpf('1e-45')
        print('arm',n,'m',m,'s*n^20',mp.nstr(s*n**20,12))
def rotation():
    # Exact rational recurrence for both transfer orientations and guard.
    a,b=1,0
    for j in range(201):
        assert a*a+b*b==25**j
        assert 5**j+a>=1
        assert F(1)+F(a,5**j)-F(1,2*5**j)>0
        a,b=3*a-4*b,4*a+3*b
    print('rotation and leakage tests passed through 200')
def pulse():
    # Sparse Fock action from scratch, with arbitrarily long compressed
    # full-rank central chain u_i=e_i+e_{i+1}, final u=e_{k-1}
    from itertools import combinations
    for k in range(2,8):
        # outer L0,L,R,R0 from 0 to 3; k central; k-2 private
        inward=[[(1,4),(1,5)]]+[
            [(4+k+j-1,4+j),(4+k+j-1,5+j)] for j in range(1,k-1)
        ]+[[(2,3+k)]]
        flip=lambda t:[(y,x) for x,y in t]
        U,V=inward[0],inward[-1]
        A,D=[(0,1)],[(3,2)]
        sweep=inward[1:-1]
        projector=sweep+[flip(t) for t in reversed(sweep)]
        events=[U,A,V,flip(V),U,flip(U),flip(A),flip(D),flip(V),V,flip(U),D]
        word=[]
        for step in events:
            word.append(step)
            if any(x>=4 or y>=4 for x,y in step): word+=projector
        assert len(word)==12+16*(k-2)
        total=0
        for initial in combinations(range(2*k+2),k+1):
            state=sum(1<<x for x in initial)
            p={state:1}
            for step in word:
                tmp={}
                for z,val in p.items():
                    for x,y in step:
                        if (z>>x)&1 and not (z>>y)&1:
                            zz=z^(1<<x)^(1<<y)
                            sign=(-1)**((z>> (min(x,y)+1))&((1<<(abs(x-y)-1))-1)).bit_count()
                            tmp[zz]=tmp.get(zz,0)+val*sign
                p=tmp
                if not p: break
            total+=p.get(state,0)
        assert total<0
        print('central chain',k,'order',len(word),'trace',total)
if __name__=='__main__':
    cones()
    witness()
    rotation()
    pulse()
