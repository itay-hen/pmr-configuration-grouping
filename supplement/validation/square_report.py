import numpy as np
ref=np.loadtxt("controls.dat")
for l in (2,3,4,8,16):
    a=np.loadtxt(f"square{l}.txt")
    assert (a[:,1]==np.arange(32)).all()
    m=a[:,3:9].mean(0)
    s=a[:,3:9].std(0,ddof=1)/np.sqrt(32)
    print(int(a[0,0]),"samples",int(sum(a[:,2])),"mean",m,"se",s,"depth",int(max(a[:,9])))
    if l<=3:print("z",(m[:3]-ref[l-2])/s[:3])
    d=a[:,6]-a[:,5]
    print('count vs insertion SE',d.mean()/d.std(ddof=1)*np.sqrt(len(d)))
