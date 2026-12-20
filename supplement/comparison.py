"""Reconstruct the comparison columns from traces plus independent probe runs."""
from pathlib import Path
import numpy as np
from analyze_chain import bridge,archive
from math import exp,sqrt,log,hypot
path=Path(__file__).resolve().parent
r0=0.010508069780683017
ref=np.loadtxt(path/'probe_results.txt',skiprows=1).reshape(-1,2,9)
D=np.load(archive)
for a,b in ref:
    n=int(a[0]);assert b[0]==n and a[1]==0 and b[1]==1
    v=np.stack([D['x%d_%d'%(n,j)] for j in range(5)])
    l=np.array([sum(bridge(v[i,k],v[i+1,k]) for i in range(4)) for k in range(8)])
    m=l.mean();se=l.std(ddof=1)/sqrt(len(l))
    y=.4*v[-1].mean(1)/(6*n)
    raw=r0**n*a[3]/b[3]
    print('N',n,'sign',raw,'se',raw*hypot(a[4]/a[3],b[4]/b[3]))
    print('ratio chain',exp(m),'se',exp(m)*se,'probe',a[3],'se',a[4])
    print('combined z log ratio',(m-log(a[3]))/hypot(se,a[4]/a[3]),
          'V',(y.mean()-a[5])/hypot(y.std(ddof=1)/sqrt(len(y)),a[6]))
