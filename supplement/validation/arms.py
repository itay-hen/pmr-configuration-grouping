"""Finite continuant checks on the legal path of Paper I. No claim on other sectors."""
import mpmath as mp
mp.mp.dps=70
def resolve(n):
    def cost(a,b):return 1+(0<a<n)+(0<b<n)
    pots=[cost(n,0)]
    for j in range(n):
        a=n-j;b=j+1
        pots.extend([cost(a,j)+1]*a)
        pots.extend([cost(a-1,j)+1]*a)
        pots.append(cost(a-1,j))
        pots.extend([cost(a-1,j)+1]*b)
        pots.extend([cost(a-1,b)+1]*b)
        pots.append(cost(a-1,b))
    m=1+n*(2*n+4)
    assert len(pots)==m and pots==pots[::-1] and 1<=min(pots)<=max(pots)<=4
    ga=mp.mpf(n)**-6
    def inv(p):
        t,u=mp.mpf(0),mp.mpf(1)
        for i,c in enumerate(p):
            d=1+int(0<i<m-1)+c*ga
            t,u=u,d*u-t
        return 1/u
    lo,z,hi=[inv(k) for k in ([4]*m,pots,[1]*m)]
    assert 0<lo<z<hi
    if n<=4:
        import numpy as np
        v=np.diag([1+int(0<i<m-1)+c*float(ga) for i,c in enumerate(pots)])-np.eye(m,k=1)-np.eye(m,k=-1)
        assert abs(np.linalg.inv(v)[0,-1]/float(z)-1)<1e-10
    print(n,m,*(mp.nstr(x/n**4,12) for x in [lo,z,hi]))
print('n m n^20 times (lower, s, upper)')
for n in (2,3,4,8,16,32,64,128):resolve(n)
