"""Check the signed integer conditional sampler with piecewise external fields."""
from conditional import Loop,F,Random
from checks import A
from scipy.linalg import expm
import numpy as np
import math
def run(B,colors,dt,fields,seed=710):
    cap=Loop(B,colors,dt,fields,0).cap_for(35)
    L=Loop(B,colors,dt,fields,cap)
    z=float(L.shifted_trace())*math.exp(-float(L.shift))
    def trace(factor):
        T=np.eye(len(B))
        for ts,d in zip(dt,fields):
            T=T@expm((factor*np.array(B,float)+np.diag([d[a] for a in colors]))*float(ts))
        return T
    U=trace(1)
    oracle=U.trace()
    assert abs(z/oracle-1)<1.e-11
    step=1.e-5
    q=(trace(1+step).trace()-trace(1-step).trace())/(2*step*oracle)
    root=sum(U[i,i] for i,a in enumerate(colors) if a==0)/oracle
    rng=Random(seed); counts=[]
    for _ in range(4000):
        a,x,k=L.sample(rng)
        assert k>=len(x) and all(0<t<sum(dt) for t,b in x)
        counts.append([len(x),int(a==0)])
    counts=np.array(counts)
    print('d',len(B),'cap',cap,'Z',z,'rel. trace error',abs(z/oracle-1))
    for name,tr,m,e in zip(['jumps','root zero'],[q,root],counts.mean(0),counts.std(0,ddof=1)/math.sqrt(len(counts))):
        print(name,'oracle %.7f sample %.7f SE %.7f z %.3f'%(tr,m,e,(m-tr)/e))
        assert abs(m-tr)<5*e
if __name__=='__main__':
    B=[[F(int(z),10) for z in row] for row in A]
    run(B,[i//5 for i in range(15)],[F(2,5),F(3,5)],[[0,1,-1],[1,0,-1]])
    # Includes true jumps that leave the visible color unchanged.
    run([[0,1,1],[1,0,1],[1,1,0]],[0,0,1],[F(1,2),F(1,4)],[[0,-1],[-1,1]])
