// C++17. Fixed N=2 per tile on average. Stratified continuous-time bridges.
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
using Real=double;
using U=uint64_t;
int m,L,N,V,dim,cut,draws;
int pc(int x){return __builtin_popcount((unsigned)x);}
int bit(int x,int i){return x>>i&1;}
struct Edge{int i,j;};
vector<Edge> E;
vector<int> st,idx;
struct Row{int d;int dst[19],sg[19],e[19];};
vector<Row> rows;
vector<pair<int,int>> reps;
int phase(int x,int i,int j){return pc(x&((1<<max(i,j))-(1<<(min(i,j)+1))))%2?-1:1;}
vector<int> sect[7];int rankk[64];
struct Spec{double w[20],P[20][20];};
Spec spec[2][7];
void setup(){
 for(int b=0;b<m;b++)for(int j=0;j<6;j++)E.push_back({6*b+j,6*b+(j+1)%6});
 for(int b=0;b<m;b++)for(int j=0;j<6;j+=2)E.push_back({6*b+j,6*((b+1)%m)+(j+3)%6});
 idx.resize(1<<L,-1);
 for(int x=0;x<(1<<L);x++)if(pc(x)==N){idx[x]=st.size();st.push_back(x);}
 dim=st.size(); rows.resize(dim);
 vector<bool> seen(1<<L);
 for(int id=0;id<dim;id++){
    int x=st[id];Row &r=rows[id];r.d=0;
    for(int e=0;e<int(E.size());e++){
        auto [a,b]=E[e];if(bit(x,a)==bit(x,b))continue;
        int k=r.d++;r.dst[k]=idx[x^(1<<a)^(1<<b)];r.sg[k]=phase(x,a,b);r.e[k]=e;
    }
    assert(r.d<=3*N);
    if(seen[x])continue;
    int cnt=0;
    // tile translations, port rotations/reflections. Odd rotations reverse tile order.
    for(int h=0;h<m;h++)for(int g=0;g<6;g++)for(int s:{-1,1}){
       int y=0;
       for(int i=0;i<L;i++)if(bit(x,i)){
          int j=6*((h+m+(g%2?-1:1)*(i/6))%m)+(6+s*(i%6)+g)%6;
          y|=1<<j;
       }
       if(!seen[y])cnt++;seen[y]=true;
    }
    reps.push_back({id,cnt});
 }
 for(int x=0;x<64;x++){auto &a=sect[pc(x)];rankk[x]=a.size();a.push_back(x);}
 ifstream f("spectra"+to_string(V)+".txt");assert(f.good());
 for(auto &arr:spec)for(int n=0;n<=6;n++){
    auto &A=arr[n];int d=sect[n].size();
    for(int i=0;i<d;i++)f>>A.w[i];
    for(int i=0;i<d;i++)for(int j=0;j<d;j++)f>>A.P[i][j];
 }assert(f);
}
struct Mark{double time;int port;int before;bool hop;};
struct Obs{double raw,fix,nums,freeN,neg,moves,cross;};
struct Kern{double M[20][20];};
void kernel(Kern& K,double tau,int n,int f){
 auto &A=spec[f][n];int d=sect[n].size();
 double w[20];
 for(int i=0;i<d;i++)w[i]=exp(tau*A.w[i]);
 for(int i=0;i<d;i++)for(int j=0;j<=i;j++){
    double sum=0;
    for(int a=0;a<d;a++)sum+=A.P[i][a]*w[a]*A.P[j][a];
    K.M[i][j]=K.M[j][i]=sum;
 }
}
// Return tile trace and selected diagonal element. Local fermionic generators
// include the ring seam sign. Port operators include local ordering signs.
double block(vector<Mark> const& marks,double beta,int n0,int root,int f,double &rootVal){
 if(marks.empty()){
   auto &A=spec[f][n0];int d=sect[n0].size();double z=0;
   for(int i=0;i<d;i++){
    double v=exp(beta*A.w[i]);z+=v;
    if(pc(root)==n0)rootVal+=v*A.P[rankk[root]][i]*A.P[rankk[root]][i];
   }
   return z;
 }
 int a=n0;for(auto e:marks){
  if(a<e.before||a>5+e.before)return 0;
  if(e.hop)a+=1-2*e.before;
 }assert(a==n0);
 int n=n0,r=sect[n0].size();Kern G{},T,K; for(int i=0;i<r;i++)G.M[i][i]=1;
 double prev=0;
 for(int k=0;k<=int(marks.size());k++){
    bool last=k==int(marks.size());
    Mark e=last?Mark{beta,0,0,false}:marks[k];int d=sect[n].size();
    kernel(K,e.time-prev,n,f);prev=e.time;
    int newn=n+(e.hop?1-2*e.before:0);
    for(int i=0;i<int(sect[newn].size());i++)fill(T.M[i],T.M[i]+r,0.);
    for(int i=0;i<d;i++){
       int x=sect[n][i];if(!last&&bit(x,e.port)!=e.before)continue;
       int to=e.hop?rankk[x^(1<<e.port)]:i;
       int sg=f&&e.hop&&pc(x&((1<<e.port)-1))%2?-1:1;
       for(int j=0;j<d;j++){
          double factor=K.M[i][j]*sg;
          for(int l=0;l<r;l++)T.M[to][l]+=factor*G.M[j][l];
       }
    }
    n=newn;
    for(int i=0;i<int(sect[n].size());i++)copy(T.M[i],T.M[i]+r,G.M[i]);
 }
 if(pc(root)==n0)rootVal=G.M[rankk[root]][rankk[root]];
 double tr=0;for(int i=0;i<r;i++)tr+=G.M[i][i];return tr;
}
double rnd(mt19937_64 &rng){return (rng()>>11)*0x1p-53;}
Obs bridge(int root,double beta,const vector<double>&cdf, const vector<double>&M,mt19937_64 &rng){
 int q=lower_bound(cdf.begin(),cdf.end(),rnd(rng)*cdf.back())-cdf.begin();
 vector<double> times(q);for(auto &t:times)t=beta*rnd(rng);sort(times.begin(),times.end());
 vector<Mark> marks[3];int id=root,raw=1,pref=1,nHop=0,nC=0;
 for(int step=0;step<q;step++){
   int x=st[id];const Row &r=rows[id]; const double *B=&M[(q-step-1)*dim];
   double u=rnd(rng)*B[dim+id]*(3*N*(1+.5*V));int k=0;bool hop=u>=r.d*(.5*V)*B[id];
   if(hop){
    u-=r.d*(.5*V)*B[id];
    for(;k<r.d-1;k++){if(u<B[r.dst[k]])break;u-=B[r.dst[k]];}
    raw*=r.sg[k];id=r.dst[k];nHop++;
   }else k=uniform_int_distribution<int>(0,r.d-1)(rng);
   if(r.e[k]<L)continue;
   auto [i,j]=E[r.e[k]];
   for(int a:{i,j})marks[a/6].push_back({times[step],a%6,bit(x,a),hop});
   if(hop){
      nC++;
      int a=bit(x,i)?i:j,b=i+j-a;
      if((pc(x&((1<<(a/6*6))-1))+pc((x^(1<<a))&((1<<(b/6*6))-1)))%2)pref*=-1;
   }
 }
 assert(id==root);double total[2],local[2],num[2];
 for(int f=0;f<2;f++){
    local[f]=num[f]=f?pref:1;double poly[7]={1};
    for(int b=0;b<m;b++){
        double tmp[7]={},diag=0;int z=(st[root]>>(6*b))&63;
        for(int n=0;n<=N;n++){
            double tr=block(marks[b],beta,n,z,f,diag);
            if(n==pc(z))num[f]*=tr;
            for(int j=n;j<=N;j++)tmp[j]+=tr*poly[j-n];
        }
        copy(tmp,tmp+7,poly);local[f]*=diag;
    }
    total[f]=poly[N]*(f?pref:1);
 }
 assert(local[0]>0&&num[0]>0&&total[0]>0);
 double a=local[1]/local[0],b=num[1]/num[0],c=total[1]/total[0];
 if(max({abs(a),abs(b),abs(c)})>1.000002){cerr<<"unstable ratio"<<endl;abort();}
 return {double(raw),a,b,c,double(c<0),double(nHop),double(nC)};
}

int main(int argc,char**argv){
 assert(argc==4);m=atoi(argv[1]);V=atoi(argv[2]);draws=atoi(argv[3]);
 assert(m==2||m==3);L=6*m;N=m*2;
 double R=3*N*(1+.5*V);cut=ceil(3*R*3+50);
 setup();
 cerr<<"orbits "<<reps.size()<<" cut "<<cut<<endl;
 vector<string> out(reps.size());
 #pragma omp parallel for schedule(dynamic)
 for(int h=0;h<int(reps.size());h++){
  auto [root,size]=reps[h];vector<double>M((cut+1)*dim);double Z[2][3];ostringstream file;
  file<<setprecision(15);
  for(int f=1;f>=0;f--){
    M[root]=1;
    for(int n=0;n<cut;n++){
      double *B=&M[n*dim];
      for(int i=0;i<dim;i++){
        auto &r=rows[i];double v=.5*V*r.d*B[i];
        if(f)for(int k=0;k<r.d;k++)v+=r.sg[k]*B[r.dst[k]];
        else for(int k=0;k<r.d;k++)v+=B[r.dst[k]];
        B[i+dim]=v/R;
      }
    }
    for(int b=1;b<=3;b++){
        vector<double> cdf(cut+1);double term=1,sum=0;
        for(int n=0;n<=cut;n++){
            sum+=term*M[n*dim+root];cdf[n]=sum;term*=b*R/(n+1);
        }
        Z[f][b-1]=sum;
        if(f)continue;
        mt19937_64 rng(7030550000ULL+V*10000000+m*1000000+h*10+b);
        for(int j=0;j<draws;j++){
           Obs y=bridge(root,b,cdf,M,rng);
           file<<b<<" "<<st[root]<<" "<<size<<" "<<sum<<" "<<Z[1][b-1]<<" "<<y.raw<<" "<<y.fix<<" "<<y.nums<<" "<<y.freeN<<" "<<y.moves<<" "<<y.cross<<"\n";
        }
    }
  }
  out[h]=file.str();if(h%100==0)cerr<<h<<endl;
 }
 for(auto &s:out)cout<<s;
 return 0;
}
