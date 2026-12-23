# usage: python3 validate.py "[(tiles,N,beta),...]"
import numpy as np,subprocess,sys
import exact as X
from concurrent.futures import ThreadPoolExecutor
T=eval(sys.argv[1])
def f(a):
    (n,N,b),r=a
    return np.loadtxt(subprocess.run(['./tori',str(n),str(b),str(9700+r),'3000','10','200','3',str(N),'2'],capture_output=True,text=True,check=True).stdout.splitlines())
for t in T:
    x=X.exact2(*t)
    with ThreadPoolExecutor(2) as e:d=np.array(list(e.map(f,[(t,r) for r in range(8)])))
    m=d.mean((0,1));e=np.maximum(d.mean(1).std(0,ddof=1)/8**.5,d.reshape(80,-1).std(0,ddof=1)/80**.5)
    print(t,'s0 exact %.5f mc %.5f(%.5f) z %.2f'%(x[0],m[0],e[0],(m[0]-x[0])/e[0]),'order %.4f mc %.4f(%.4f) z %.2f'%(x[1],m[4],e[4],(m[4]-x[1])/e[4]),flush=True)
