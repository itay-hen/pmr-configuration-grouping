"""Explore every state reachable from all legal endpoints by local rewrites.
A cell (content,head) has content 0/1/2 for blank/bit0/bit1,
and head 0,1,2,3 for none, U, L0, L1. Check the signed graph support.
"""
from itertools import product
from collections import Counter
import numpy as np
from collections import deque
T=np.c_[np.ones(5),np.cos(2*np.pi*np.arange(5)/5),np.sin(2*np.pi*np.arange(5)/5)]
def step(state):
    hub,tape=state
    n=len(tape)//6
    mode=hub[0]
    def edit(p,*cells):
        return tape[:p]+tuple(cells)+tape[p+len(cells):]
    if mode=='H':
        _,mu=hub
        for i in range(1,6):
            if not tape[i*n][0]: yield ('R',i,mu),tape
    if mode=='A':
        _,i=hub
        for mu in range(3):
            if not tape[0][0] and T[i-1,mu]: yield ('R',i,mu),tape
    if mode=='R':
        _,i,mu=hub
        if not tape[i*n][0]: yield ('H',mu),tape
        if not tape[0][0] and T[i-1,mu]: yield ('A',i),tape
        for arm in (0,i):
            pos=arm*n
            val,head=tape[pos]
            if val and not head: yield ('W',i,mu,arm),edit(pos,(val,1))
    if mode=='C':
        _,i,mu,bit=hub
        for arm in (0,i):
            pos=arm*n
            val,head=tape[pos]
            if not head: yield ('W',i,mu,arm),edit(pos,(val,bit+1))
    if mode=='W':
        _,i,mu,arm=hub
        pos=arm*n
        val,head=tape[pos]
        if head==1 and val: yield ('R',i,mu),edit(pos,(val,0))
        if head>=2: yield ('C',i,mu,head-1),edit(pos,(val,0))
    for p,(val,head) in enumerate(tape):
        if not head:continue
        if p%n==n-1 or not tape[p+1][0]:
            if head==1 and val: yield hub,edit(p,(0,val+1))
            if head>=2 and not val: yield hub,edit(p,(head-1,1))
        if p%n<n-1:
            nxt,h2=tape[p+1]
            if not h2 and val and (nxt or head>=2):
                yield hub,edit(p,(val,0),(nxt,head))
        if p%n:
            prev,h2=tape[p-1]
            if not h2 and prev and (val or head>=2):
                yield hub,edit(p-1,(prev,head),(val,0))
def endpoints(a):
    n=len(a)
    for pos in range(6):
        t=tuple((a[i%n] if i//n==pos else 0,0) for i in range(6*n))
        if pos:
            yield ('A',pos),t
        else:
            for mu in range(3): yield ('H',mu),t
def check(n):
    counts=Counter(); seen=set()
    for word in product((1,2),repeat=n):
        ep=list(endpoints(word)); target=list(endpoints(word[::-1]))
        for state in ep[:3]:
            assert len(list(step(state)))==5
            for first in step(state):
                i,mu=first[0][1:]
                prev=state; current=first; length=0
                while current[0][0] not in ('H','A'):
                    assert current not in seen
                    seen.add(current)
                    length+=1
                    opts=list(step(current))
                    assert prev in opts
                    opts.remove(prev)
                    if not opts:
                        assert not T[i-1,mu]
                        break
                    assert len(opts)==1
                    prev,current=current,opts[0]
                assert length==2*n*n+4*n+1
                if T[i-1,mu]:
                    assert current==target[2+i] and prev in list(step(current))
                    counts['through']+=1
                else: counts['stub']+=1
        for state in ep[3:]:
            assert len(list(step(state)))==np.count_nonzero(T[state[0][1]-1])
    print(n,'bits',len(seen),'interior states',dict(counts))
if __name__=='__main__':
    for n in range(1,7):check(n)
