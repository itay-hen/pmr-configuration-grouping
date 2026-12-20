import numpy as np,sys
from math import comb
def report(path):
 data=np.loadtxt(path)
 print(path)
 for b in range(1,4):
    x=data[data[:,0]==b]
    N=int(x[0,1]).bit_count()
    assert np.isfinite(x).all()
    roots,count=np.unique(x[:,1],return_counts=True)
    d=count[0]
    assert all(count==d)
    assert x[:,2].sum()==comb(3*N,N)*d
    assert max(abs(x[:,8]))<=1.00001
    w=x[:,2]*x[:,3]
    w/=w.sum()
    exact=w@(x[:,4]/x[:,3])
    def meanse(y):
        z=y.reshape(-1,d)
        sd=np.linalg.norm(w[::d]*z.std(axis=1,ddof=1))*np.sqrt(d)
        return w@y,sd
    print('beta',b,'raw, ED %.9f'%exact,len(x),'draws')
    for k in range(5,9):
        mu,s=meanse(x[:,k])
        p,a=meanse(abs(x[:,k]))
        print(k,'mean %.6f (%.6f) z %.2f'%(mu,s,(mu-exact)/s),'abs %.6f (%.6f) improved %.7f (%.7f)'%(p,a,exact/p,exact*a/p**2))
    print('neg mass',meanse(np.maximum(0,-x[:,8])),'negative',sum(x[:,8]<0),'hops', w@x[:,9],'cross',w@x[:,10])
if __name__=='__main__':
 for p in sys.argv[1:]:report(p)

