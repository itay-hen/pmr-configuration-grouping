"""Enclose block exponential traces using interval Taylor sums with a norm tail."""
from mpmath import iv as v
from math import factorial
v.dps=48
q=v.mpf
a=(v.sqrt(5)-1)/4;b=(v.sqrt(5)+1)/4
x=v.sqrt(1-a*a);y=v.sqrt(1-b*b)
T=[[1,1,0],[1,a,x],[1,-b,y],[1,-b,-y],[1,a,-x]]
h=q(3)/10
K=176
def single(use_abs,g):
    # 6*||B+alpha Q|| <= 6*(sqrt(10)+.81**2/(2*.3)) < 26
    assert g>=0 and g<q(".81")
    A=v.zeros(8)
    for i,row in enumerate(T):
        for j,t in enumerate(row):
            A[i,5+j]=A[5+j,i]=6*(abs(t) if use_abs else t)
    alpha=g*g*(v.exp(12*h)-1)/(v.exp(12*h)+1)/(2*h)
    for i in range(8): A[i,i]=6*alpha*(53 if i<5 else 5)/64
    # The leading omitted term bounds the whole tail up to a geometric factor.
    tail=8*q(26)**(K+1)/factorial(K+1)/(1-q(26)/(K+2))
    R=v.eye(8)
    for j in range(K,0,-1): R=v.eye(8)+(A*R)/j
    return sum(R[i,i] for i in range(8))+q([-1,1])*tail
z=single(False,q(0));za=single(True,q(0))
print('free sign',z/za)
for s in ['0.04','0.4']:
    g=q(s)
    high=single(False,g)/za
    low=z/single(True,g)
    moment=single(False,2*g)/z
    print('g',s,'lower base',low,'upper base',high,'second moment base',moment)
    for n in [1,2,4,8,16,32]:
        print(n,'raw upper',high**n,'variance upper',moment**n-1)
    if s=='0.04':
        assert high<q('.010581') and high**16<q('2.47e-32') and moment**16-1<q('.553')
    else:
        assert high<q('.021133') and high**32<q('2.51e-54')
