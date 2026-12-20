// Fixed-filling fermions. The proposal samples charge records by signed suffix contraction.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
using namespace std;
mt19937_64 gen;
double uni(){ return (gen()>>11)*0x1.0p-53; }
const double beta0=8,J=.02;
const int maxq=220;
int ns,Q;
struct Row{
 vector<uint64_t> start;
 vector<int> dst;
 void load(istream& in){
    int k; in>>k;assert(in&&k>=0);
    start.resize(k);dst.resize(k);
    for(int j=0;j<k;j++) in>>dst[j]>>start[j];
    assert(in&&is_sorted(start.begin(),start.end())&&(!k||!start[0]));
 }
 int pick()const{
    assert(!dst.empty());if(dst.size()==1)return dst[0];
    auto u=gen();
    if(dst.size()<=4){
        int j=dst.size()-1;
        while(u<start[j])--j;
        return dst[j];
    }
    return dst[upper_bound(start.begin(),start.end(),u)-start.begin()-1];
 }
};
Row root;vector<int>X,finish;
vector<Row> jump;
void init(){
 ifstream f("prefix.dat");f>>ns>>Q;assert(ns==369&&Q==maxq);
 X.resize(ns);finish.resize(ns);
 for(auto&v:X)f>>v;
 for(auto&v:finish)f>>v;
 root.load(f);jump.resize(Q*ns);
 for(auto&row:jump)row.load(f);
}
struct Path{int q;int x[maxq+1];double end[maxq+1];};
void propose(Path& p){
 int r=root.pick();p.q=r/ns;int state=r%ns;
 assert(p.q<=Q && !(p.q%2));
 p.x[0]=X[state];
 for(int i=0;i<p.q;i++){
   state=jump[(p.q-i-1)*ns+state].pick();
   p.x[i+1]=X[state];
   p.end[i]=uni();
 }
 assert(finish[state]>0&&p.x[0]==p.x[p.q]);
 sort(p.end,p.end+p.q);p.end[p.q]=1.;
}
double pairmean(const Path& a,const Path& b){
 int i=0,j=0;double t=0,s=0;
 while(true){
    double u=min(a.end[i],b.end[j]);
    s+=(u-t)*a.x[i]*b.x[j]; if(u==1)return s;
    if(a.end[i]==u)++i;
    if(b.end[j]==u)++j;
    t=u;
 }
}
int main(int argc,char**argv){
 assert(argc==4);init();
 int n=atoi(argv[1]),m=n==2?6000:n==8?4000:n==32?3000:1200;
 cout<<setprecision(14);
 for(int rep=atoi(argv[2]);rep<atoi(argv[3]);rep++){
    gen.seed(83100000+1000*n+rep);
    vector<Path> s(n); vector<double> links(n-1);Path p{};
    for(auto &x:s)propose(x);
    for(int i=0;i<n-1;i++)links[i]=pairmean(s[i],s[i+1]);
    double q=0,g=0;long long tries=0;
    uniform_int_distribution<int> pick(0,n-1);
    for(int k=-200;k<m;k++){
      for(int j=0;j<n;j++){
        int i=pick(gen);int deg=(i>0)+(i+1<n);
        for(;;){
          if(k>=0)tries++;
          propose(p);
          double left=i?pairmean(p,s[i-1]):0, right=i+1<n?pairmean(p,s[i+1]):0;
          if(uni()<exp(beta0*(J*(left+right)-abs(J)*deg))){
             s[i]=p;if(i)links[i-1]=left;if(i+1<n)links[i]=right;break;
          }
        }
      }
      if(k>=0){
         for(auto&x:s)q+=x.q;
         for(double x:links)g+=x;
      }
    }
    for(int i=0;i<n-1;i++)assert(links[i]==pairmean(s[i],s[i+1]));
    cout<<n<<" "<<rep<<" "<<q/(m*n*beta0)<<" "<<g/(m*(n-1))<<" "<<double(m*n)/tries<<" "<<tries<<endl;
 }
}

