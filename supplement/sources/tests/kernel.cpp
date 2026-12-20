#include <vector>
#include <algorithm>
#include <cmath>
struct Jump { long id,state; double time; };
extern "C" void integrate(long n,long size,long nx,long nz, double *w,long *a,long *z,long *ix,double *t,long *u,long *iz,double *s,long *v,double *obs,double beta,double *out){
  const long m=8*n;
  std::vector<std::vector<Jump>> jobs(size);
  for(long j=0;j<nx;j++) jobs[ix[j]/n].push_back({ix[j]%n,u[j],t[j]});
  for(long j=0;j<nz;j++) jobs[iz[j]/m].push_back({n+iz[j]%m,v[j],s[j]});
  for(long k=0;k<size;k++){
    auto& events=jobs[k];
    std::sort(events.begin(),events.end(),[](auto l,auto r){return l.time<r.time;});
    auto aa=a+k*n; auto zz=z+k*m;
    std::vector<double> field(m,0.);
    double val=0.,last=0.,total=0.;
    for(long j=0;j<m;j++){
      for(long i=0;i<n;i++)
        for(long p=0;p<5;p++) field[j]+=obs[5*aa[i]+p]*w[(5*i+p)*m+j];
      val+=field[j]*(1-2*zz[j]);
    }
    for(auto e: events){
      total+=(e.time-last)*val;
      last=e.time;
      if(e.id<n){
        const auto i=e.id;
        for(long p=0;p<5;p++){
          const double dx=obs[5*e.state+p]-obs[5*aa[i]+p];
          if(dx==0.)continue;
          for(long j=0;j<m;j++){
            double d=dx*w[(5*i+p)*m+j]; field[j]+=d; val+=d*(1-2*zz[j]);
          }
        }
        aa[i]=e.state;
      }else{
        auto j=e.id-n;
        val+=2*(zz[j]-e.state)*field[j]; zz[j]=e.state;
      }
    }
    out[k]=total+(beta-last)*val;
  }
}
