// Marked-record average sign on tori of n hexagonal tiles, N fermions on 6n sites, V/t=2.
// The unsigned reference (hard-core hopping plus (v/2)P_ne on every bond) is sampled by a
// stochastic series expansion with directed worm updates (heat-bath exits). The bond weights
// include a constant C and a hole field h. N fluctuates and only histories at the target N are
// used. At fixed N the added terms are a constant, so deleting their letters leaves exactly the
// measure of the original expansion. Every such history is contracted exactly tile by tile,
// with and without the fermionic signs. Output per bin: mean Y, mean |Y|, fraction Y<0,
// (the measurement is taken at every skip-th visit to N, which keeps the conditional measure stationary)
// matching letters, letters, sweeps per measurement.
// Arguments: tiles beta seed warmup bins per_bin skip N h0
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
typedef vector<double> Mat; // row-major
struct Sector{int d;vector<int> st;array<int,64> id;};
Sector S[7];
struct Eig{Mat V;vector<double> e;};
Eig E[2][7]; // [statistics][number]
int jw(int s,int i){return __builtin_popcount(s&((1<<i)-1))&1?-1:1;}
void jacobi(Mat a,int n,Eig&r){
 r.V.assign(n*n,0);for(int i=0;i<n;i++)r.V[i*n+i]=1;
 for(int sweep=0;sweep<100;sweep++){double off=0;for(int i=0;i<n;i++)for(int j=0;j<i;j++)off+=a[i*n+j]*a[i*n+j];if(off<1e-28)break;
  for(int p=0;p<n;p++)for(int q=p+1;q<n;q++){if(fabs(a[p*n+q])<1e-300)continue;
   double th=(a[q*n+q]-a[p*n+p])/(2*a[p*n+q]),t=(th>=0?1:-1)/(fabs(th)+sqrt(th*th+1)),c=1/sqrt(t*t+1),s=t*c;
   for(int k=0;k<n;k++){double x=a[k*n+p],y=a[k*n+q];a[k*n+p]=c*x-s*y;a[k*n+q]=s*x+c*y;}
   for(int k=0;k<n;k++){double x=a[p*n+k],y=a[q*n+k];a[p*n+k]=c*x-s*y;a[q*n+k]=s*x+c*y;}
   for(int k=0;k<n;k++){double x=r.V[k*n+p],y=r.V[k*n+q];r.V[k*n+p]=c*x-s*y;r.V[k*n+q]=s*x+c*y;}}}
 r.e.resize(n);for(int i=0;i<n;i++)r.e[i]=a[i*n+i];}
const double v=2;
void setup(){
 for(int k=0;k<7;k++){S[k].id.fill(-1);for(int s=0;s<64;s++)if(__builtin_popcount(s)==k){S[k].id[s]=S[k].st.size();S[k].st.push_back(s);}S[k].d=S[k].st.size();
  for(int f=0;f<2;f++){int n=S[k].d;Mat a(n*n,0);
   for(int c=0;c<n;c++){int s=S[k].st[c];for(int j=0;j<6;j++){int p=j,q=(j+1)%6;bool P=s>>p&1,Q=s>>q&1;if(P==Q)continue;a[c*n+c]+=v/2;
     int from=P?p:q,to=P?q:p;int m=s^(1<<from);int sg=f?jw(s,from)*jw(m,to):1;int u=m|(1<<to);a[S[k].id[u]*n+c]+=sg;}}
   jacobi(a,n,E[f][k]);}}}
struct Op{double t;int type,port;}; // 0 annihilate,1 create,2 n=1 projector,3 n=0 projector
// returns coefficients A(k), scaled by exp(scale)
void local(const vector<Op>&ops,double b,int f,array<double,7>&A){
 static thread_local Mat M,X;
 for(int k0=0;k0<7;k0++){int k=k0,d0=S[k0].d,d=d0;M.assign(d0*d0,0);for(int i=0;i<d0;i++)M[i*d0+i]=1;double t=0;bool dead=false,first=true;
  auto prop=[&](double dt){const Eig&e=E[f][k];X.assign(d*d0,0);
   if(first){for(int a=0;a<d;a++)for(int j=0;j<d0;j++)X[a*d0+j]=e.V[j*d+a];}
   else for(int i=0;i<d;i++)for(int a=0;a<d;a++){double w=e.V[i*d+a];for(int j=0;j<d0;j++)X[a*d0+j]+=w*M[i*d0+j];}
   for(int a=0;a<d;a++){double w=exp(dt*e.e[a]);for(int j=0;j<d0;j++)X[a*d0+j]*=w;}
   M.assign(d*d0,0);for(int i=0;i<d;i++)for(int a=0;a<d;a++){double w=e.V[i*d+a];for(int j=0;j<d0;j++)M[i*d0+j]+=w*X[a*d0+j];}first=false;};
  for(auto&o:ops){prop(o.t-t);t=o.t;int nk=k+(o.type==1)-(o.type==0);if(nk<0||nk>6){dead=true;break;}
   int nd=S[nk].d;X.assign(nd*d0,0);
   for(int i=0;i<d;i++){int s=S[k].st[i];bool occ=s>>o.port&1;int u;double sg=1;
     if(o.type==0){if(!occ)continue;u=s^(1<<o.port);if(f)sg=jw(s,o.port);}
     else if(o.type==1){if(occ)continue;u=s|(1<<o.port);if(f)sg=jw(s,o.port);}
     else{if(occ!=(o.type==2))continue;u=s;}
     int r=S[nk].id[u];for(int j=0;j<d0;j++)X[r*d0+j]+=sg*M[i*d0+j];}
   swap(M,X);k=nk;d=nd;}
  A[k0]=0;if(dead||k!=k0)continue;prop(b-t);for(int i=0;i<d;i++)A[k0]+=M[i*d0+i];}}
int main(int c,char**a){
 assert(c==10);double h=atof(a[9]);int Nnow=0;int n=atoi(a[1]);double b=atof(a[2]);int seed=atoi(a[3]),warm=atoi(a[4]),bins=atoi(a[5]),per=atoi(a[6]),skip=atoi(a[7]);
 setup();mt19937_64 g(seed);auto U=[&]{return uniform_real_distribution<double>(0,1)(g);};auto pick=[&](int m){return uniform_int_distribution<int>(0,m-1)(g);};
 int L=6*n,N=atoi(a[8]);
 // tile translations for ports 0,2,4, summing to zero
 int A1,A2,P;if(n==3)A1=3,A2=1,P=0;else if(n==4)A1=2,A2=2,P=0;else if(n==7)A1=7,A2=1,P=0;else if(n==9)A1=3,A2=3,P=0;else if(n==12)A1=6,A2=2,P=0;else abort();(void)P;
 auto shift=[&](int r,int k){ // k=0,1,2
  if(n==3)return(r+1)%3;
  if(n==7){int d[3]={1,2,4};return(r+d[k])%7;}
  if(n==12){ // Z^2 modulo (2,2),(-2,4): canonical representatives by search
   static vector<array<int,2>> rep;if(rep.empty()){for(int x=0;x<12&&rep.size()<12;x++)for(int y=0;y<12;y++){bool ok=true;for(auto&q:rep){int dx=x-q[0],dy=y-q[1];int p=4*dx+2*dy,s=-2*dx+2*dy;if(p%12==0&&s%12==0)ok=false;}if(ok)rep.push_back({x,y});}assert(rep.size()==12);}
   int d[3][2]={{1,0},{0,1},{-1,-1}};int x=rep[r][0]+d[k][0],y=rep[r][1]+d[k][1];
   for(int i=0;i<12;i++){int dx=x-rep[i][0],dy=y-rep[i][1];if((4*dx+2*dy)%12==0&&(-2*dx+2*dy)%12==0)return i;}abort();}
  int x=r%A1,y=r/A1;if(k==0)x++;else if(k==1)y++;else x--,y--;x=(x+A1)%A1;y=(y+A2)%A2;return y*A1+x;};
 struct Bond{int i,j;bool m;};vector<Bond> B;
 for(int r=0;r<n;r++){for(int j=0;j<6;j++)B.push_back({6*r+j,6*r+(j+1)%6,false});for(int k=0;k<3;k++)B.push_back({6*r+2*k,6*shift(r,k)+(2*k+3)%6,true});}
 {vector<int> deg(L);for(auto&x:B)deg[x.i]++,deg[x.j]++;for(int x:deg)assert(x==3);}
 int nb=B.size(),nop=0;int cut=60+int(6*nb*b);const double C=.25;
 vector<int> op(cut,-1),off(cut,0),s(L);for(int i=0;i<N;i++)s[i*(L/N)]=1;
 auto W=[&](int a,int d,int e,int f)->double{ // bottom i,j ; top i,j
  if(a==e&&d==f)return C+h*(2-a-d)/3+(a!=d?v/2:0);
  if(a==f&&d==e&&a!=d)return 1;return 0;};
 vector<int> X,first(L),last(L),vs;vector<char> l;long visited=0;int nw=5;
 auto sweep=[&]{
  for(int p=0;p<cut;p++){if(op[p]<0){int q=pick(nb);double w=W(s[B[q].i],s[B[q].j],s[B[q].i],s[B[q].j]);if(U()*(cut-nop)<nb*b*w)op[p]=q,off[p]=0,nop++;}
   else if(!off[p]){int q=op[p];double w=W(s[B[q].i],s[B[q].j],s[B[q].i],s[B[q].j]);if(U()*nb*b*w<cut-nop+1)op[p]=-1,nop--;}
   else swap(s[B[op[p]].i],s[B[op[p]].j]);}
  if(nop>cut*4/5){int m=cut*5/4;op.resize(m,-1);off.resize(m,0);cut=m;}
  X.assign(4*cut,-1);l.assign(4*cut,0);vs.clear();fill(first.begin(),first.end(),-1);fill(last.begin(),last.end(),-1);
  for(int p=0;p<cut;p++)if(op[p]>=0){vs.push_back(p);int t[2]={B[op[p]].i,B[op[p]].j};
   for(int k=0;k<2;k++){l[4*p+k]=s[t[k]];if(last[t[k]]<0)first[t[k]]=4*p+k;else X[last[t[k]]]=4*p+k,X[4*p+k]=last[t[k]];last[t[k]]=4*p+2+k;}
   if(off[p])swap(s[t[0]],s[t[1]]);l[4*p+2]=s[t[0]];l[4*p+3]=s[t[1]];}
  for(int i=0;i<L;i++)if(first[i]>=0)X[first[i]]=last[i],X[last[i]]=first[i];
  if(!vs.empty())for(int w=0;w<nw;w++){int j0=4*vs[pick(vs.size())]+pick(4),j=j0;
   while(true){visited++;int p=j/4;char*q=&l[4*p];q[j%4]^=1;double r[4],t=0;
    for(int x=0;x<4;x++){q[x]^=1;t+=r[x]=W(q[0],q[1],q[2],q[3]);q[x]^=1;}
    double u=U()*t;int x=0;while(x<3&&(u-=r[x])>=0)x++;while(r[x]==0)x--;q[x]^=1;
    int e=4*p+x;if(e==j0)break;j=X[e];if(j==j0)break;}}
  for(int p:vs)off[p]=l[4*p]!=l[4*p+2];
  for(int i=0;i<L;i++)s[i]=first[i]>=0?l[first[i]]:pick(2);
  Nnow=0;for(int x:s)Nnow+=x;};
 vector<vector<Op>> O(n);vector<double> tm;
 vector<char> keep;int nkeep=0;auto measure=[&](int&nm)->double{
  keep.assign(cut,0);nkeep=0;{vector<int> z=s;for(int p=0;p<cut;p++)if(op[p]>=0){auto&x=B[op[p]];if(off[p]){keep[p]=1;swap(z[x.i],z[x.j]);}else if(z[x.i]!=z[x.j])keep[p]=U()*W(z[x.i],z[x.j],z[x.i],z[x.j])<v/2;nkeep+=keep[p];}}
  for(auto&o:O)o.clear();tm.resize(nkeep);for(auto&x:tm)x=b*U();sort(tm.begin(),tm.end());
  vector<int> z=s,K(n);for(int i=0;i<L;i++)K[i/6]+=s[i];int eps=1,q=0;nm=0;
  for(int p=0;p<cut;p++)if(keep[p]){auto&x=B[op[p]];double t=tm[q++];
   if(x.m){nm++;int from=z[x.i]?x.i:x.j,to=z[x.i]?x.j:x.i;assert(z[from]&&!z[to]);
    if(off[p]){int A=from/6,C=to/6,cnt=0;for(int r=0;r<A;r++)cnt+=K[r];K[A]--;for(int r=0;r<C;r++)cnt+=K[r];K[C]++;if(cnt&1)eps=-eps;
      O[A].push_back({t,0,from%6});O[C].push_back({t,1,to%6});}
    else{O[from/6].push_back({t,2,from%6});O[to/6].push_back({t,3,to%6});}}
   if(off[p])swap(z[x.i],z[x.j]);}
  assert(z==s);double r[2];
  double lg[2];for(int f=0;f<2;f++){vector<double> c(N+1,0);c[0]=1;double l=0;
   for(int i=0;i<n;i++){array<double,7> A;local(O[i],b,f,A);vector<double> e(N+1,0);double mx=0;for(int x=0;x<=N;x++)if(c[x]!=0)for(int k=0;k<7&&x+k<=N;k++)e[x+k]+=c[x]*A[k];
    for(double w:e)mx=max(mx,fabs(w));if(mx==0)return 0;for(double&w:e)w/=mx;l+=log(mx);c=e;}
   r[f]=c[N];lg[f]=l;}
  return eps*r[1]/r[0]*exp(lg[1]-lg[0]);};
 {double hs=0;int nh=0;long vt=0;for(int i=0;i<warm;i++){visited=0;sweep();
  if(i%20==19&&i<warm/2)nw=max(1,min(2000,int(1+nw*(4.0*nop+4)/(vt/20.0+1)))),vt=0;else vt+=visited;
  if(i<warm/2){h=max(0.0,h+1.0/sqrt(i+10.)*(Nnow-N)/sqrt(double(L)));if(i>=warm/4)hs+=h,nh++;}if(i==warm/2)h=hs/nh;}fprintf(stderr,"h %g worms %d nop %d\n",h,nw,nop);}
  long nsw=0;for(int bin=0;bin<bins;bin++){double y=0,ay=0,no=0,neg=0,ml=0;int nm;nsw=0;for(int i=0;i<per;i++){{int k=0;do{sweep();nsw++;if(Nnow==N)k++;}while(k<skip);}double x=measure(nm);assert(fabs(x)<1+1e-6);y+=x;ay+=fabs(x);neg+=x<0;ml+=nm;no+=nkeep;}
  printf("%.10g %.10g %.10g %.10g %.10g %.10g\n",y/per,ay/per,neg/per,ml/per,no/per,double(nsw)/per);}
}
