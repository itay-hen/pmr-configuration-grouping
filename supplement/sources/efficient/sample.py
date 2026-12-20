"""Continuous-time two-site PMR test. A special faster implementation via bounded rejection.
Independent draws of the two-site distribution. Also supports a chain heat-bath sweep.
This prototype uses floating point and a negligible single-site Poisson tail.
"""
import numpy as np
from math import acos, cos, exp, sqrt
from scipy.stats import poisson
from scipy.linalg import eigh
from checks import A
class Triangles:
    def __init__(self,beta,g=.06,seed=8142):
        self.beta=beta; self.g=g; self.rng=np.random.default_rng(seed)
        k=np.arange(int(2*beta+16*sqrt(2*beta)+80))
        mass=poisson.pmf(k,2*beta)*(1+2*(-.5)**k)
        self.cdf=np.cumsum(mass)/mass.sum(); self.cdf[-1]=1
        self.power=(-.5)**k
    def free(self):
        # A closed scalar loop conditioned on return, then accept the trace factor.
        while True:
            k=int(self.cdf.searchsorted(self.rng.random(),side='right'))
            a=int(self.rng.integers(3)); x=a; p=[a-1]; net=0
            for t,u in enumerate(self.rng.random(k)):
                j=k-1-t; b=(x+1)%3; c=(x+2)%3
                v=self.power[j]
                B=1+(2 if a==b else -1)*v; C=1+(2 if a==c else -1)*v
                if u*(B+C)<B:x=b;net+=1
                else:x=c;net-=1
                p.append(x-1)
            assert x==a and net%3==0
            if 5*self.rng.random()<=3+2*cos(acos(.6)*(net//3)):
                return np.sort(self.rng.random(k)*self.beta),np.asarray(p)
    def pair(self,x,y):
        t=np.r_[0.,np.sort(np.r_[x[0],y[0]]),self.beta]
        def at(z):return z[1][np.searchsorted(z[0],t[:-1],side='right')]
        return float(np.diff(t)@(at(x)*at(y)))/self.beta
    def update(self,neighbors):
        # An exact conditional rejection rule in ideal arithmetic. Can be expensive at large beta.
        while True:
            x=self.free()
            val=self.g*sum(self.pair(x,y) for y in neighbors)
            if self.rng.random()<exp(self.beta*(val-abs(self.g)*len(neighbors))):return x
    def sweep(self,state):
        for i in self.rng.permutation(len(state)):
            state[i]=self.update([state[j] for j in (i-1,i+1) if 0<=j<len(state)])
    def independent_pair(self):
        while True:
            x,y=self.free(),self.free()
            val=self.pair(x,y)
            if self.rng.random()<exp(self.beta*(self.g*val-abs(self.g))):
                return val,len(x[0])+len(y[0]),x[1][0]*y[1][0]
def oracle(beta,g):
    D=np.diag(np.repeat([-1.,0.,1.],5));P=np.kron(D,D)
    K=(np.kron(A,np.eye(15))+np.kron(np.eye(15),A))/10
    vals,V=eigh(K+g*P)
    w=np.exp(beta*(vals-vals[-1])); w/=sum(w)
    def mean(F):return float(np.diag(V.T@F@V)@w)
    return np.array([mean(P),beta*mean(K),mean(P)])
if __name__=='__main__':
    for b in (8,16):
        sim=Triangles(b); M=50000
        data=np.array([sim.independent_pair() for _ in range(M)])
        target=oracle(b,sim.g)
        err=data.std(axis=0,ddof=1)/sqrt(M)
        print('beta',b,'independent samples',M)
        for label,a,m,e in zip(['mean pair','jump count','root pair'],target,data.mean(axis=0),err):
            print(label,'oracle %.8f estimate %.8f SE %.8f z %.3f'%(a,m,e,(m-a)/e))
            assert abs(m-a)<5*e
