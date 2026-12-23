import os;os.makedirs("out",exist_ok=True)
import subprocess,random,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def do(t):
    n,b,r=t;f=Path(f'out/{n}_{b}_{r}.dat')
    if f.exists():return
    f.write_text(subprocess.run(['./tori',str(n),str(b),str(8600000+10000*n+int(1000*b)+r),'4000','20','300','3',str(2*n),'2'],capture_output=True,text=True,check=True).stdout)
T=[(n,b,r) for r in range(8) for n in(12,9,7,4,3) for b in(2,1.5,1)]
t=time.time()
with ThreadPoolExecutor(4) as e:list(e.map(do,T))
print('done',time.time()-t)
