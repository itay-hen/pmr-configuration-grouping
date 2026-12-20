"""Compile Paper V's signed completion probabilities for the Paper III block.
Exact integer branch masses. Cumulative intervals use 64-bit floors.
"""
from pathlib import Path
from math import factorial,gcd
from collections import defaultdict
from itertools import combinations
from functools import reduce
import numpy as np
assert __debug__
S=list(combinations(range(6),2))
import sys
rotate='--rotate' in sys.argv
scaleB=25 if rotate else 5
links=[(0,1,25),(1,2,15),(1,3,20),(2,4,-7),(3,4,24),(4,5,25)] if rotate else [(0,1,5),(1,2,5),(2,4,3),(3,4,4),(4,5,5)]
Q=220
T=np.zeros((15,15),dtype=object)
labels=defaultdict(list)
for i,s in enumerate(S):
    label=(int(0 in s),int(1 in s),len(set(s)&{2,3}),int(4 in s),int(5 in s))
    labels[label].append(i)
    for a,b,w in links:
        if a in s and b not in s:
            j=S.index(tuple(sorted(set(s)-{a}|{b})))
            T[i,j]=T[j,i]=w*(-1)**sum(a<t<b for t in s)
groups=list(labels.values())
charge=[x[2]-1 for x in labels]
Tg=[[T[np.ix_(y,x)] for y in groups] for x in groups]
states=[]; seen={}
def register(r,a,M):
    key=r,a,tuple(M.ravel())
    if key not in seen:
        seen[key]=len(states)
        states.append((r,a,M))
    return seen[key]
roots=[register(i,i,np.eye(len(g),dtype=object)) for i,g in enumerate(groups)]
edges=[]
for r,a,M in states:
    e=[]
    for b,L in enumerate(Tg[a]):
        N=L@M; scale=reduce(gcd,N.ravel())
        if scale:e.append((register(r,b,N//scale),scale))
    edges.append(e)
assert len(states)==369
def end(i):
    r,a,M=states[i]
    return int(M.trace()) if r==a else 0
def make():
    # Independent verification at all remaining lengths: matrix powers vs
    # dynamic summation of continuations on the signed primitive states.
    z=list(map(end,range(len(states))))
    assert min(z)>=0
    power=np.eye(15,dtype=object)
    order=[]; rows=[]; count=0
    for q in range(Q+1):
        orderscale=8**q*scaleB**(Q-q)*(factorial(Q)//factorial(q))
        assert sum(z[i] for i in roots)==power.trace()
        for i in roots:
            if z[i]:order.append((q*len(states)+i,z[i]*orderscale))
        nextz=[]
        for i,(r,a,M) in enumerate(states):
            mass=sum(M[l,k]*power[g,h] for k,g in enumerate(groups[r]) for l,h in enumerate(groups[a]))
            assert mass==z[i] and mass>=0
            count+=1
            e=[(j,t*z[j]) for j,t in edges[i] if z[j]]
            assert all(w>0 for j,w in e)
            nextz.append(sum(w for j,w in e))
            if q<Q:rows.append(e)
        z=nextz; power=T@power
    def emit(e,out):
        s=sum(m for j,m in e)
        acc=0
        print(len(e),file=out)
        for j,m in e:
            print(j,(acc<<64)//s,file=out)
            acc+=m
    with open('rotated.dat' if rotate else 'prefix.dat','w') as out:
        print(len(states),Q,file=out)
        print(*(charge[a] for r,a,M in states),file=out)
        print(*(end(i) for i in range(len(states))),file=out)
        emit(order,out)
        for e in rows:emit(e,out)
    print('states, signed matrices containing a negative entry, edges',len(states),sum(int((M<0).any()) for r,a,M in states),sum(map(len,edges)))
    print('power identities checked',count,'order-root choices',len(order),'largest outdegree',max(map(len,edges)))
    print('free mean q',sum((j//len(states))*w for j,w in order)/sum(w for j,w in order))
if __name__=='__main__': make()

