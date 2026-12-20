"""Run the count-and-signature discovery algorithm on named Hamiltonians."""
from discover import Model
compass=[(3,0,0),(6,6,0),(12,0,0),(24,24,0)]
models=[
 ('transverse Ising',5,[(1<<j,0,0) for j in range(5)],[3,6,12,24]),
 ('open compass',5,compass,[10]),
 ('compass plus Z1',5,compass,[10,1]),
 ('cluster chain',5,[(1<<j,((1<<j)>>1|2<<j)&31,0) for j in range(5)],[]),
 ('directed XZ ring',5,[(1<<j,1<<((j-1)%5),0) for j in range(5)],[31])]
for (name,n,terms,E),key in zip(models,['positive','positive','negative','positive','outside']):
    M=Model(n,terms,E)
    out=M.discover()
    print(name,out)
    assert out['status']==key
    if key=='negative': assert M.run(0,out['word'])==(0,2)

