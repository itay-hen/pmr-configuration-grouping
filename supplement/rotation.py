"""Check the two-particle star in Paper III using ordered Fock basis signs."""
import numpy as np
from scipy.stats import unitary_group
rng=np.random.default_rng(60235)
for _ in range(2000):
    alpha=rng.uniform(.01,np.pi/2-.01)
    u,v=(unitary_group.rvs(2,random_state=rng)@np.array([[1,np.cos(alpha)],[0,np.sin(alpha)]])).T
    center,outer,a=(1,0,u) if abs(np.prod(u))>=abs(np.prod(v)) else (4,5,v)
    T=np.zeros((6,6),complex)
    T[outer,center]=1
    T[2:4,center]=a
    T+=T.T.conjugate().copy()
    root=(1<<center)+(1<<outer)
    w=root; weight=1
    phase=np.exp(1j*rng.uniform(-np.pi,np.pi,64))
    for i,j in [(center,2),(outer,center),(center,3),(2,center),(center,outer),(3,center)]:
        assert (w>>i)&1 and not (w>>j)&1
        v=w^(1<<i)
        sign=(-1)**((w%2**i).bit_count()+(v%2**j).bit_count())
        k=v^(1<<j)
        weight*=phase[k]*T[j,i]*sign*phase[w].conjugate()
        w=k
    assert w==root and abs(weight/abs(np.prod(a))**2+1)<1e-12
print("2000 complex rotations and diagonal gauges, 2000 negative six-hop products")
