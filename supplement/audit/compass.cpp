// Random scan for a chain of coupled five-spin compass cells.
// Compile with c++ -O3 -std=c++17 compass.cpp -o compass
#include <algorithm>
#include <iostream>
#include <random>
#include <cmath>
#include <array>
#include <cassert>
#include <iomanip>
#include <vector>
using namespace std;
constexpr double beta0=8, D=.6, J=.02;
constexpr int cap=180;
using Mat=array<array<double,2>,2>;
double field[2],score[2],cdf[2*cap+2];
Mat P[2][cap+1];
mt19937_64 eng;
double unif(){return (eng()>>11)*0x1.0p-53;}
void setup(){
 double s=1+.64+1.21+.81,u=1.21+.81+.64*.81,acc=0;
 for(int r=0;r<2;r++){
  int sign=1-2*r;
  double a=sqrt(s+2*sign*sqrt(u));
  field[r]=a;
  score[r]=(.8+sign*.8*.81/sqrt(u))/(a*a*beta0);
  Mat A{};A[0][1]=A[1][0]=a;A[1][1]=2*D;
  P[r][0][0][0]=P[r][0][1][1]=1;
  for(int k=0;k<=cap;k++){
   if(k)for(int i=0;i<2;i++)for(int j=0;j<2;j++)for(int h=0;h<2;h++)
     P[r][k][i][j]+=beta0/k*A[i][h]*P[r][k-1][h][j];
   acc+=P[r][k][0][0]+P[r][k][1][1];cdf[r*(cap+1)+k]=acc;
  }
 }
 for(double &x:cdf)x/=acc;
}
struct Path{int root;double y;vector<double> t;};
Path proposal(){
 int a=upper_bound(begin(cdf),end(cdf),unif())-begin(cdf),r=a/(cap+1),k=a%(cap+1);
 auto *Q=P[r];
 int b=unif()*(Q[k][0][0]+Q[k][1][1])<Q[k][0][0]?0:1,i=b;
 Path p{1-2*b,0,{}};
 vector<double> times(k);for(double& x:times)x=unif();
 sort(times.begin(),times.end());
 for(double x:times){
   --k;
   double f=field[r]*Q[k][1-i][b],s=2*D*i*Q[k][i][b];
   assert(f+s>0);
   if(unif()*(f+s)<f){p.t.push_back(x); i=1-i;}
 }
 assert(i==b);
 p.y=p.t.size()*score[r];p.t.push_back(1.);
 return p;
}
double pairmean(const Path& x,const Path& y){
 int a=0,b=0,s=x.root*y.root;double last=0,sum=0;
 for(;;){
   double t=min(x.t[a],y.t[b]);sum+=s*(t-last);
   if(t==1.) return sum;
   if(x.t[a]==t){a++;s=-s;}
   if(y.t[b]==t){b++;s=-s;}
   last=t;
 }
}
int main(int argc, char** argv){
 setup();
 cout<<setprecision(12)<<"n replicate meanYY parity_product acceptance\n";
 for(int n:{2,4,16,32})for(int r=(argc>2?60:(argc>1?12:0));r<(argc>2?180:(argc>1?60:12));r++){
  if(argc>1 && n!=4)continue;
  eng.seed(231016+409*n+r);vector<Path> x(n);
  for(Path& p:x)p=proposal();
  double total=0,yy=0;int count=0;
  int m=6000;
  for(int t=-200*n;t<m*n;t++){
    int i=int(n*unif()),d=(i>0)+(i+1<n);
    for(;;){
      Path p=proposal(); if(t>=0)count++;
      double q=0;if(i)q+=pairmean(p,x[i-1]);if(i+1<n)q+=pairmean(p,x[i+1]);
      if(unif()<=exp(beta0*J*(q-d))){x[i]=move(p);break;}
    }
    if(t>=0 && t%n==n-1){
      for(auto& p:x)yy+=p.y;
      for(int l=1;l<n;l++)total+=pairmean(x[l-1],x[l]);
    }
  }
  cout<<n<<" "<<r<<" "<<yy/(m*n)<<" "<<total/(m*(n-1))<<" "<<double(n*m)/count<<endl;
 }
}
