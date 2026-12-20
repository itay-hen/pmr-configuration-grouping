"""Verify competing groupings on the three-qubit packet example."""
from pauli import model_from_h
from packets import packet_test
from collections import defaultdict
from itertools import product
from discover import bits
from math import sqrt, exp
with open('packets.pmr') as f:
    lines=f.readlines()
M,names=model_from_h(lines)
assert M.discover()['status']=='negative'
assert packet_test(lines)[1]=={1:{(0,0):(2,0)},2:{(0,0):(2,0)}}
cnt=0;closed=0
for k in range(9):
    d=defaultdict(int)
    for w in product(range(4),repeat=k):
        a=tuple(M.sig[i] for i in w)
        for x in range(8):
            y,e=M.run(x,w)
            if y==x:d[x,a]+=1j**e;closed+=1
    for (x,a),v in d.items():
        assert v==2**(k//2) and a.count(1)%2==0 and a.count(2)%2==0
    cnt+=len(d)
print('packet walk check through order 8',closed,'closed walks in',cnt,'nonempty classes')
print('cell sign upper bound per cell at beta=8',8*exp(-8*(2-sqrt(2)-.2)))
