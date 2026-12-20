// Independent block bridges from powers of the Gram matrix, all probes traced analytically.
// Real-time interval variables below represent imaginary time in [0,6].
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <random>
#include <vector>
#include <cmath>
#include <cassert>
using namespace std;
struct Jump{double t; int b,a; bool operator<(const Jump& j) const{return t<j.t;}};
int main(int argc,char**argv){
 if(argc!=4)return 1;
 int N=atoi(argv[1]),M=8*N, ab=atoi(argv[2]),reps=atoi(argv[3]);
 mt19937_64 rng(753311+N*100+ab);uniform_real_distribution<>un(0,1);
 auto select=[&](const double* p,int n){return int(discrete_distribution<int>(p,p+n)(rng));};
 double pw[51][5][5]={},weights[51]={},T[5][3],W[5];
 for(int i=0;i<5;i++){
  T[i][0]=1;T[i][1]=cos(i*2*acos(-1.)/5);T[i][2]=sin(i*2*acos(-1.)/5);
  if(ab)for(double &x:T[i])x=abs(x);
  pw[0][i][i]=1;
 }
 for(int i=0;i<5;i++)for(int j=0;j<5;j++)for(int a=0;a<3;a++)pw[1][i][j]+=T[i][a]*T[j][a];
 weights[0]=8;double coeff=1;
 for(int l=1;l<=50;l++){
  if(l>1)for(int i=0;i<5;i++)for(int j=0;j<5;j++)for(int a=0;a<5;a++)pw[l][i][j]+=pw[l-1][i][a]*pw[1][a][j];
  coeff*=36./((2*l)*(2*l-1));
  for(int i=0;i<5;i++)weights[l]+=2*coeff*pw[l][i][i];
 }
 vector<vector<double>> field(M,vector<double>(6*N));
 for(int s=0;s<M;s++)for(int b=0;b<N;b++)for(int a=0;a<6;a++)
  for(int i=0;i<5;i++)field[s][6*b+a]+=.4/sqrt(M)*(__builtin_popcount((5*b+i)&s)%2?-1:1)*((a==i)-.125);
 double sw=0,sww=0,sy=0,swy=0,swyy=0,maxw=0;
 vector<int> initial(N);vector<Jump> ev; vector<double> ts;
 for(int rep=0;rep<reps;rep++){
  ev.clear();
  for(int b=0;b<N;b++){
   int k=select(weights,51);
   if(!k){initial[b]=min(5,int(8*un(rng)));continue;}
   for(int i=0;i<5;i++)W[i]=pw[k][i][i];
   int root=select(W,5),a=root;
   vector<int> seq;
   for(int j=k-1;j>=0;j--){
    seq.push_back(a);seq.push_back(5);
    for(int i=0;i<5;i++) W[i]=pw[1][a][i]*pw[j][i][root];
    a=select(W,5);
   }
   assert(a==root);
   // Uniform cyclic shift of the closed skeleton before sampling the event times.
   int r=int(un(rng)*2*k);
   initial[b]=seq[r];
   ts.resize(2*k);for(auto &t:ts)t=6*un(rng);sort(ts.begin(),ts.end());
   for(double t:ts){r=(r+1)%(2*k);ev.push_back({t,b,seq[r]});}
  }
  sort(ev.begin(),ev.end());
  double weight=1, slope=0;
  // Transfer and logarithmic g derivative via simultaneous 2x2 products.
  vector<int> cur;
  for(const auto& f:field){
   cur=initial;double x=0,last=0;
   for(int b=0;b<N;b++)x+=f[6*b+cur[b]];
   double A=1,B=0,C=0,D=1,da=0,db=0,dc=0,dd=0;
   auto interval=[&](double t){
    double dt=t-last;last=t;double r=sqrt(x*x+.09),sh=sinh(r*dt),ch=cosh(r*dt);
    double q=sh/r,dr=x*x/r,dq=(dt*ch-q)*dr/r,p=ch+x*q,o=ch-x*q,l=.3*q;
    double dp=sh*dt*dr+x*(q+dq),doo=sh*dt*dr-x*(q+dq),dl=.3*dq;
    double na=p*A+l*C,nb=p*B+l*D,nc=l*A+o*C,nd=l*B+o*D;
    double ea=p*da+l*dc+dp*A+dl*C, eb=p*db+l*dd+dp*B+dl*D;
    dc=l*da+o*dc+dl*A+doo*C;dd=l*db+o*dd+dl*B+doo*D;da=ea;db=eb;
    A=na;B=nb;C=nc;D=nd;
   };
   for(auto j:ev){
    interval(j.t);
    x+=f[6*j.b+j.a]-f[6*j.b+cur[j.b]];cur[j.b]=j.a;
   }
   interval(6);
   weight*=(A+D)/(2*cosh(1.8));slope+=(da+dd)/(A+D);
  }
  double y=slope/(6*N);
  sw+=weight;sww+=weight*weight;sy+=weight*y;swy+=weight*weight*y;swyy+=weight*weight*y*y;maxw=max(maxw,weight);
 }
 double mu=sy/sw;
 cout<<setprecision(12)<<N<<" "<<ab<<" "<<reps<<" "<<sw/reps<<" "<<sqrt((sww-sw*sw/reps)/(reps-1)/reps)<<" "<<mu<<" "<<sqrt(swyy-2*mu*swy+mu*mu*sww)/sw<<" "<<sw*sw/sww<<" "<<maxw/sw<<"\n";
}
