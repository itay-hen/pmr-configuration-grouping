"""Conditional pair at fixed exterior fields, plus a full-chain cache check."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
src=Path(__file__).resolve().parent
lib=Path(sys.argv[1]).resolve()
driver=r'''
#define PMR_PROBE_TEST
#include "chain_mc.cpp"
int main(){
    for(int seed=30;seed<42;seed++){
        gen.seed(seed);
        Path a{},b{},exterior{};
        for(auto p:{&a,&b,&exterior}){p->state[0]=1;p->end[0]=1.;}
        Field f{},g{};f[1]=beta0*.18;g[1]=-beta0*.11;
        auto act=[&](const Path& x,const Path& y){
            return pair_int(exterior,x,f)+pair_int(exterior,y,g);
        };
        double x=0,y=0,q=0;
        for(int k=-6000;k<90000;k++){
            probe_pair(a,b,act);
            if(k>=0){x+=a.state[0];y+=b.state[0];q+=a.n+b.n;}
        }
        cout<<setprecision(12)<<x/90000<<" "<<y/90000<<" "<<q/90000<<"\n";
    }
}
'''
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    (p/'test.cpp').write_text(driver)
    opts=[os.getenv('CXX','c++'),'-std=c++17','-O2','-DPMR_V37','-I',lib,'-I',src]
    subprocess.run(opts+['-c',lib/'closed_proposal.cpp','-o',p/'lib.o'],check=True)
    for source in [src/'chain_mc.cpp',p/'test.cpp']:
        subprocess.run(opts+[source,p/'lib.o','-o',p/'run'],check=True)
        if source.name=='chain_mc.cpp':
            out=subprocess.check_output([p/'run','1','3','1','500','2000'],text=True)
            assert len(out.splitlines())==2000
    x=np.fromstring(subprocess.check_output([p/'run'],text=True),sep=' ').reshape(12,3)
    z=np.diag([1.,-1.])
    flip=np.array([[0.,1.],[1.,0.]])
    a,b=np.kron(z,np.eye(2)),np.kron(np.eye(2),z)
    off=-.3*(np.kron(flip,np.eye(2))+np.kron(np.eye(2),flip))
    e,u=np.linalg.eigh(off-.18*a+.11*b)
    rho=(u*np.exp(-6*e))@u.T
    target=np.array([np.trace(rho@op)/np.trace(rho) for op in [a,b,-6*off]])
    se=x.std(0,ddof=1)/np.sqrt(len(x))
    print('probe roots and order',x.mean(0),'ED',target,'SE',se)
    assert np.all(se>0) and np.all(abs(x.mean(0)-target)<6*se)
