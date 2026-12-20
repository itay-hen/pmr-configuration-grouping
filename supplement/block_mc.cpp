// Independent closed paths with exact integration of the piecewise constant interaction.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
using namespace std;
constexpr double beta0=6,g=.04,h=.3;
mt19937_64 rng(42835);
double unif(){return (rng()>>11)*0x1.0p-53;}
int choice(const double *w,int n){
 double total=0; for(int i=0;i<n;i++) total+=w[i];
 double a=unif()*total;
 for(int i=0;i<n;i++) if((a-=w[i])<0)return i;
 return n-1;
}
struct Event{double t;int site,state;};
int main(){
 double C[5][5],bw[51],pw[51];
 for(int a=0;a<5;a++)for(int b=0;b<5;b++) C[a][b]=cos(2*acos(-1.)*(a-b)/5);
 bw[0]=8;pw[0]=1;double x=1;
 for(int k=1;k<=50;k++){
   double d=2*k*(2*k-1);
   x*=5*beta0*beta0/d; bw[k]=2*x*(1+2*ldexp(1.,-k));
   pw[k]=pw[k-1]*beta0*beta0*h*h/d;
 }
 for(int N:{1,2,4,8,16}){
  int M=N*8, reps=40000;
  vector<vector<double>> f(6*N,vector<double>(M));
  for(int b=0;b<N;b++)for(int a=0;a<6;a++)for(int s=0;s<M;s++)
    for(int i=0;i<5;i++) f[6*b+a][s]+=g/sqrt(M)*(__builtin_parity((5*b+i)&s)?-1:1)*((a==i)-.125);
  vector<Event> events;vector<int>b(N),z(M);
  vector<double> field(M);double sw=0,s2=0,sy=0,s2y=0,s2yy=0;
  for(int rep=0;rep<reps;rep++){
   events.clear(); fill(field.begin(),field.end(),0.);
   for(int j=0;j<N;j++){
    int k=choice(bw,51),a=int(5*unif()),start=a;
    if(!k)b[j]=(unif()<.375?5:a);
    else {
     vector<int>states;
     for(int r=k-1;r>=0;r--){
      states.push_back(a);states.push_back(5);
      if(r){double weight[5];for(int u=0;u<5;u++)
        weight[u]=(1+C[a][u])*(1+ldexp(2*C[u][start],-r));
        a=choice(weight,5);}
     }
     int offset=unif()<.5;b[j]=states[offset]; vector<double>t(2*k);
     for(auto &u:t)u=unif();sort(t.begin(),t.end());
     for(int m=0;m<2*k;m++)events.push_back({t[m],j,states[(m+1+offset)%(2*k)]});
    }
    for(int s=0;s<M;s++)field[s]+=f[6*j+b[j]][s];
   }
   double val=0;
   for(int s=0;s<M;s++){
    z[s]=unif()<.5?1:-1;val+=field[s]*z[s];int k=choice(pw,51);
    for(int i=0;i<2*k;i++)events.push_back({unif(),N+s,0});
   }
   sort(events.begin(),events.end(),[](Event a,Event b){return a.t<b.t;});
   double integral=0,last=0;
   for(auto e:events){
    integral+=(e.t-last)*val;last=e.t;
    if(e.site>=N){int s=e.site-N;z[s]*=-1;val+=2*z[s]*field[s];}
    else{int j=e.site;
     for(int s=0;s<M;s++){
      double dx=f[6*j+e.state][s]-f[6*j+b[j]][s];field[s]+=dx;val+=dx*z[s];}
     b[j]=e.state;
    }
   }
   integral+=(1-last)*val;
   double w=exp(beta0*integral),y=integral/N;
   sw+=w;s2+=w*w;sy+=w*y;s2y+=w*w*y;s2yy+=w*w*y*y;
  }
  double mu=sy/sw;
  cout<<setprecision(10)<<"N "<<N<<" trials "<<reps<<" ratio "<<sw/reps<<" se "<<sqrt((s2-sw*sw/reps)/(reps*(reps-1.)))<<" interaction "<<mu<<" se "<<sqrt(s2yy-2*mu*s2y+mu*mu*s2)/sw<<" ESS "<<sw*sw/s2<<endl;
 }
}
