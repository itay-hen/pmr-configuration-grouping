// Whole-worldline independence Metropolis for the Hadamard example.
// One process per replica. Output is a complete record of post-burn-in measurements.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <random>
#include <vector>
using namespace std;
constexpr double beta0=6,h=.3;
mt19937_64 gen;
double u(){return (gen()>>11)*0x1.0p-53;}
int draw(const double *w,int n){
 double sum=0;for(int i=0;i<n;i++)sum+=w[i];double r=sum*u();
 for(int i=0;i<n;i++)if((r-=w[i])<0)return i;
 return n-1;
}
double C[5][5],bw[51],pw[51];
struct Path{
 int n,state[102];double end[102];
 void times(int k){
  n=2*k;
  for(int i=0;i<n;i++)end[i]=u();
  sort(end,end+n);end[n]=1;
 }
 void probe(){
  times(draw(pw,51));state[0]=u()<.5?-1:1;
  for(int i=1;i<=n;i++)state[i]=-state[i-1];
 }
 void block(){
  int k=draw(bw,51),o=int(u()*5),a=o;
  times(k);
  if(!k){state[0]=u()<.375?5:o;return;}
  for(int j=0;j<k;j++){
   state[2*j]=a;state[2*j+1]=5;
   int r=k-j-1;
   if(r){double w[5];for(int b=0;b<5;b++)
    w[b]=(1+C[a][b])*(1+ldexp(2*C[b][o],-r));
    a=draw(w,5);}
  }
  if(u()<.5)rotate(state,state+1,state+n);
  state[n]=state[0];
 }
};
using Field=array<double,6>;
double pair_int(const Path& a,const Path& z,const Field& f) {
 int i=0,j=0;double last=0,out=0;
 for(;;){
   double t=min(a.end[i],z.end[j]);
   out+=(t-last)*f[a.state[i]]*z.state[j];
   if(t==1)return out;
   last=t;
   if(a.end[i]==t)i++;
   if(z.end[j]==t)j++;
 }
}
#ifdef PMR_V37
#include "probe_pair.hpp"
#endif
#ifndef PMR_PROBE_TEST
int main(int argc,char** argv){
 if(argc!=6)return 1;
 int N=stoi(argv[1]),M=8*N,step=stoi(argv[2]),rep=stoi(argv[3]),burn=stoi(argv[4]),runs=stoi(argv[5]);
 double g=.1*step;
 gen.seed(15477912+10000*N+100*step+rep);
 for(int a=0;a<5;a++)for(int b=0;b<5;b++)C[a][b]=cos(2*acos(-1.)*(a-b)/5);
 bw[0]=8;pw[0]=1;double ff=1;
 for(int k=1;k<=50;k++){
  double d=2*k*(2*k-1);
  ff*=5*beta0*beta0/d;bw[k]=2*ff*(1+2*ldexp(1.,-k));pw[k]=pw[k-1]*beta0*beta0*h*h/d;
 }
 vector<Field> f(N*M,Field{});
 for(int b=0;b<N;b++)for(int s=0;s<M;s++)for(int a=0;a<6;a++)
  for(int i=0;i<5;i++) f[b*M+s][a]+=beta0/sqrt(M)*(__builtin_parity((5*b+i)&s)?-1:1)*((a==i)-.125);
 vector<Path> A(N),Z(M); Path proposal{};
 for(auto &a:A)a.block();
 for(auto &z:Z)z.probe();
 if(rep%2){for(auto &a:A){a.n=0;a.end[0]=1;a.state[0]=0;}
  for(auto &z:Z){z.n=0;z.end[0]=1;z.state[0]=1;}}
 vector<double> cache(N*M),tmp(M);
 for(int b=0;b<N;b++)for(int s=0;s<M;s++)cache[b*M+s]=pair_int(A[b],Z[s],f[b*M+s]);
 for(int sweep=-burn;sweep<runs;sweep++){
  int ac=0,az=0;
  for(int b=0;b<N;b++){
   double delta=0;
   for(int s=0;s<M;s++)delta-=cache[b*M+s];
   proposal.block();
   for(int s=0;s<M;s++)delta+=(tmp[s]=pair_int(proposal,Z[s],f[b*M+s]));
   if(log(u())<g*delta){ac++;A[b]=proposal;for(int s=0;s<M;s++)cache[b*M+s]=tmp[s];}
  }
  for(int s=0;s<M;s++){
   double delta=0;
   proposal.probe();
   for(int b=0;b<N;b++) delta+=(tmp[b]=pair_int(A[b],proposal,f[b*M+s]))-cache[b*M+s];
   if(log(u())<g*delta){az++;Z[s]=proposal;for(int b=0;b<N;b++)cache[b*M+s]=tmp[b];}
  }
#ifdef PMR_V37
  // One extra pair proposal per sweep. The original proposals and
  // their acceptance counters keep their original meaning.
  int i=uniform_int_distribution<int>(0,M-1)(gen);
  int j=uniform_int_distribution<int>(0,M-2)(gen);
  if(j>=i)++j;
  auto action=[&](const Path& x,const Path& y){
    double sum=0;
    for(int b=0;b<N;++b) sum+=pair_int(A[b],x,f[b*M+i])+pair_int(A[b],y,f[b*M+j]);
    return g*sum;
  };
  if(probe_pair(Z[i],Z[j],action)){
    for(int b=0;b<N;++b)for(int s:{i,j})cache[b*M+s]=pair_int(A[b],Z[s],f[b*M+s]);
  }
#endif
  if(sweep>=0){
   double value=0;for(double y:cache)value+=y;
   if(sweep%200==0){
    double fresh=0;for(int b=0;b<N;b++)for(int s=0;s<M;s++) fresh+=pair_int(A[b],Z[s],f[b*M+s]);
    assert(abs(fresh-value)<1e-9);
   }
   cout<<setprecision(14)<<value<<" "<<ac<<" "<<az<<"\n";
  }
 }
}
#endif
