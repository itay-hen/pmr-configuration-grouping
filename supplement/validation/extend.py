"""Recreate extra Paper I replicas and compare with original probe estimator."""
from pathlib import Path
import subprocess as sp,sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from io import BytesIO
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from analyze_chain import bridge,archive
file=here/'extra.npz'
if '--run' in sys.argv:
 with TemporaryDirectory() as td, ThreadPoolExecutor(max_workers=3) as pool:
    sp.run(['c++','-O3','-std=c++17',str(here.parent/'chain_mc.cpp'),'-o',td+'/run'],check=True)
    def run(t):
        n,s,r=t
        return np.loadtxt(BytesIO(sp.check_output([td+'/run',str(n),str(s),str(r),'500','6000' if n==4 else '2500'])))
    values={}
    for n in (4,32):
        for s in range(5):
            a=np.stack(list(pool.map(run,[(n,s,r) for r in range(8,24)])))
            values[f'x{n}_{s}']=a[:,:,0]
            values[f'acc{n}_{s}']=a[:,:,1:].astype(np.uint16)
    np.savez_compressed(file,**values)
base=np.load(archive);extra=np.load(file)
probe=np.loadtxt(here.parent/'probe_results.txt',skiprows=1)
for n in (4,32):
 ref=probe[(probe[:,0]==n)&(probe[:,1]==0)][0]
 for inputs in ([base],[extra],[base,extra]):
    get=lambda key:np.concatenate([v[key] for v in inputs])
    q=np.stack([get(f'x{n}_{i}') for i in range(5)])
    R=q.shape[1]
    L=np.array([sum(bridge(q[i,j],q[i+1,j]) for i in range(4)) for j in range(R)])
    y=q[-1]*.4/(6*n);m=y.mean(1)
    se=lambda a:a.std(ddof=1)/np.sqrt(len(a))
    print(n,R,L.mean(),se(L),m.mean(),se(m),get(f'acc{n}_4').mean((0,1))/[n,8*n],(L.mean()-np.log(ref[3]))/np.hypot(se(L),ref[4]/ref[3]),(m.mean()-ref[5])/np.hypot(se(m),ref[6]))
    for width in [25,100,250,500]:
        print('width',width,'variance inflation',width*y.reshape(-1,width).mean(1).var(ddof=1)/y.var(ddof=1))

