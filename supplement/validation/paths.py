"""Trace every short word by enumerating individual signed Fock paths."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference as ref
from prefix import states,edges,roots,labels,T,groups,end,rotate,scaleB
import numpy as np
from collections import defaultdict
assert __debug__
# Map the Fock order to the prefix convention independently using number projectors.
from prefix import S
order=[S.index(tuple(i for i,n in enumerate(ref.N) if n[x,x])) for x in ref.ix]
if rotate:
    a=ref.a
    L=a[0].T@a[1]+a[1].T@(.6*a[2]+.8*a[3])+(-.28*a[2]+.96*a[3]).T@a[4]+a[4].T@a[5]
    B=ref.cut(L+L.T)
else:B=ref.B
W=np.rint(scaleB*B).astype(int)
assert np.allclose(W,scaleB*B) and np.array_equal(T[np.ix_(order,order)],W)
lab=list(labels)
a=[next(j for j,g in enumerate(groups) if s in g) for s in order]
to=[np.flatnonzero(row) for row in W]
mass=defaultdict(lambda:[0,0,0])
def walk(r,x,word,t):
    if x==r:
        z=mass[word]
        z[0]+=t;z[1]+=abs(t);z[2]+=1
    if len(word)<=8:
        for y in to[x]:
            walk(r,y,word+(a[y],),t*int(W[y,x]))
for x in range(15):
    walk(x,x,(a[x],),1)
for q in (0,2,4,6,8):
    cases=[(word,v) for word,v in mass.items() if len(word)==q+1]
    for word,(target,ab,num) in cases:
        i=roots[word[0]];m=1
        for b in word[1:]:
            z=[(j,t) for j,t in edges[i] if states[j][1]==b]
            if not z:
                m=0;break
            assert len(z)==1
            i,t=z[0];m*=t
        assert target==m*end(i)>=0
    print('q',q,'paths',sum(v[2] for _,v in cases),'charge words',len(cases),'exact zeros',sum(v[0]==0 for _,v in cases),'mixed',sum(v[0]<v[1] for _,v in cases))
    witness=next(((w,v) for w,v in cases if 0<v[0]<v[1]),None)
    if witness:
        w,v=witness
        print('positive with cancellation', [lab[o] for o in w],v)
    assert sum(v[0] for _,v in cases)==np.linalg.matrix_power(T,q).trace()
    assert sum(v[1] for _,v in cases)==np.linalg.matrix_power(abs(T),q).trace()

