from ctypes import CDLL, c_long, c_double, c_void_p
from pathlib import Path
import numpy as np
mod=CDLL(str(Path(__file__).with_name('libpath.so').absolute()))
fn=mod.integrate
fn.argtypes=[c_long]*4+[c_void_p]*10+[c_double,c_void_p]
fn.restype=None
def actions(w,a,z,ix,t,u,iz,s,v,obs,beta):
    n=w.shape[0]//5
    size=len(a)//n
    vals=np.zeros(size)
    arrays=[np.require(x,dtype=d,requirements=['C','A']) for x,d in zip([w,a,z,ix,t,u,iz,s,v,obs],[float,int,int,int,float,int,int,float,int,float])]
    assert all(x.itemsize==8 for x in arrays)
    fn(n,size,len(t),len(s),*[x.ctypes.data for x in arrays],beta,vals.ctypes.data)
    return vals
