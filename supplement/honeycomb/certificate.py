"""Integer Taylor certificate for the two-edge obstruction and short-walk geometry."""
from make import edges,entry
from math import factorial,comb
import numpy as np
def geometry():
    dirs=[(1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1)]
    x=y=j=0;points=[]
    for k in [1,1,1,-1]*3:
        points.append((x,y));dx,dy=dirs[j];x+=dx;y+=dy;j=(j+k)%6
    assert len(set(points))==12 and (x,y,j)==(0,0,0)
    print("12-cycle",points)
def coeff(V,beta,m,n):
    roots=[x for x in range(64) if x.bit_count()==m]
    G=np.zeros((len(roots),)*2,dtype=object)
    for i,x in enumerate(roots):
        for a,b in edges(1)[:6]:
            if (x>>a&1)!=(x>>b&1):
                G[i,i]+=V
                G[i,roots.index(x^(1<<a)^(1<<b))]=2*entry(a,b,x)
    G*=beta
    I=np.eye(len(roots),dtype=object)
    # Horner for 2^n n! exp_n(beta G6)
    A=I.copy();D=1
    for k in range(n,0,-1):
        D*=2*k;A=D*I+G@A
    assert D==2**n*factorial(n)
    return A.trace(),sum(A[i,roots.index(x^5)]*entry(0,2,x) for i,x in enumerate(roots) if (x&5)==1)
def test(V,beta,n=220):
    z,c=map(list,zip(*(coeff(V,beta,m,n) for m in range(7))))
    D=2**n*factorial(n)
    p=sum(c[i]*c[j]*z[6-i-j] for i in range(7)for j in range(7-i))
    den=sum(z[i]*z[j]*z[6-i-j] for i in range(7)for j in range(7-i))
    # each local matrix norm <= exp(45) < 10^20, tail <= 2*45^(n+1)/(n+1)!
    # difference of three products has at most 3 tail terms in telescoping.
    err=3*comb(18,6)*2*45**(n+1)*10**40
    assert p*factorial(n+1)>err*D**3
    print(V,beta,"negative divided by empty word (one orientation)",-p/den,"error bound unnormalized",err/factorial(n+1))
if __name__=='__main__':
    geometry()
    for V in [1,2,3]:
        for beta in [1,2,3]:test(V,beta)

