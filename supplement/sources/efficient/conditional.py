"""Signed projected-loop heat bath, using integer arithmetic for every discrete mass.
Inputs should be integers or fractions.Fraction. See demo.py for an example.
The positivity of all projected jump traces is a promise. No positivity test is attempted.
"""
from fractions import Fraction as F
from math import lcm, comb
from random import Random
import numpy as np

def mat(a):
    return np.array([[F(z) for z in row] for row in a], dtype=object)

def draw(weights,rng):
    if min(weights)<0 or sum(weights)<=0:
        raise ValueError("Nonpositive total or negative completion. Check the grouping promise.")
    r=rng.randrange(int(sum(weights)))
    for i,t in enumerate(weights):
        if r<t:return i
        r-=t
    raise ArithmeticError

class Loop:
    """B must be real symmetric with zero diagonal, and colors indexed 0,...,c-1.
    durations[j] is physical interval length, fields[j][a] the diagonal of -H in color a.
    law is conditional on a cap for total true and dummy events. cap_for() is conservative.
    """
    def __init__(self,B,colors,durations,fields,cap):
        B=mat(B); self.Q=cap; self.d=len(B);self.I=I=np.eye(self.d,dtype=object)
        assert B.shape==(self.d,self.d) and (B.T==B).all() and not any(B.diagonal())
        assert len(colors)==self.d and set(colors)==set(range(max(colors)+1))
        self.indices=[np.flatnonzero(np.array(colors)==a) for a in range(max(colors)+1)]
        self.dt=list(map(F,durations));assert all(x>0 for x in self.dt)
        assert len(fields)==len(self.dt)>0 and cap>=0
        self.fields=fields; self.m=len(fields)
        b=[];c=[];self.shift=F(0)
        for h,t in zip(fields,self.dt):
            assert len(h)==len(self.indices)
            lo=min(map(F,h));self.shift-=lo*t
            b.append(B*t);c.append(np.diag([(F(h[a])-lo)*t for a in colors]).astype(object))
        self.den=D=lcm(*(x.denominator for arr in (b+c) for x in arr.flat))
        def intmat(a):return np.array([[int(z*D) for z in row] for row in a],dtype=object)
        self.b=list(map(intmat,b));self.c=list(map(intmat,c))
        self.L=[x+y for x,y in zip(self.b,self.c)]
        # Sum of interval norm bounds times their durations can replace beta * max norm.
        self.mass_bound=sum(F(max(sum(abs(z) for z in row) for row in A),D) for A in self.L)
        self.S=[None]*(self.m+1)
        scale=1; self.S[-1]=[I]
        for k in range(1,cap+1):
            scale*=k*D
            self.S[-1].append(I*scale)
        self.scale=scale
        for j in reversed(range(self.m)):
            # S[j,k] = k! D^k times the true suffix at cap k.
            # Direct sum with binomial factors, evaluated by Horner recursion.
            N=self.S[j+1]; L=self.L[j]
            self.S[j]=[]
            for k in range(cap+1):
                tmp=N[0]
                for r in range(k-1,-1,-1):
                    tmp=L@tmp+N[k-r]*comb(k,r)
                self.S[j].append(tmp)
    def cap_for(self,error_bits):
        # e<3 and log 2<1. The current cap is irrelevant to this calculation.
        return int(3*self.mass_bound)+1+error_bits
    def shifted_trace(self):
        return F(self.S[0][self.Q].trace(),self.scale)
    def sample(self,rng=None,bits=100):
        """Return (root, [(time, color after true jump),...], total letter count).
        Rounding ties raise an exception. Increase bits if this happens.
        """
        if rng is None:rng=Random()
        k=self.Q
        root=draw([sum(self.S[0][k][i,i] for i in ids) for ids in self.indices],rng)
        rows=self.indices[root];M=self.I[rows,:]
        a=root; t=F(0); out=[]; prev=F(-1)
        def close(M,N):
            return sum((M*N[:,rows].T).flat)
        for j,dt in enumerate(self.dt):
            # All suffixes below are already scaled. The binomial accounts for the
            # remaining denominator in each candidate count.
            L=self.L[j]; S=self.S[j+1]
            counts=[];Q=M
            for r in range(k+1):
                counts.append(comb(k,r)*close(Q,S[k-r]))
                if r<k:Q=Q@L
            r=draw(counts,rng)
            tail=[S[k-r]]
            for _ in range(r):tail.append(L@tail[-1])
            times=sorted(rng.getrandbits(bits) for _ in range(r))
            for u,frac in zip(reversed(range(r)),times):
                time=t+dt*F(frac,1<<bits)
                if frac==0 or time<=prev:raise ArithmeticError("Rounded time collision")
                prev=time
                J=M@self.b[j]; C=M@self.c[j]
                # Sum contributions to the trace by ending color; dummy keeps a.
                sums=(J*tail[u][:,rows].T).sum(axis=0)
                mass=[sum(sums[idx]) for idx in self.indices]+[close(C,tail[u])]
                z=draw(mass,rng)
                if z==len(self.indices):M=C
                else:
                    M=np.zeros_like(J);idx=self.indices[z];M[:,idx]=J[:,idx]
                    a=z;out.append((time,a))
            t+=dt;k-=r
        assert a==root
        return root,out,self.Q-k
