// Independent draws by exploring finite dependencies of past conditional edge updates.
#include <bits/stdc++.h>
using namespace std;
using Path=vector<double>;
struct Mat{double a[4][4]={};};
double E[8],U[4][8],Z;
Mat K(double t){
    Mat B;
    for(int i=0;i<8;i++){
        double v=exp(-t*E[i]);
        for(int a=0;a<4;a++)for(int b=0;b<4;b++)B.a[a][b]+=v*U[a][i]*U[b][i];
    }
    return B;
}
double trace(Path s){
    if(s.empty())return Z;
    sort(s.begin(),s.end());
    Mat P;for(int j=0;j<4;j++)P.a[j][j]=1;
    double t=s.back()-4;
    for(double x:s){
        Mat C=K(x-t),Q;
        for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int k=0;k<4;k++)
            Q.a[i][j]+=C.a[i][k]*P.a[k][j];
        t=x;P=Q;
    }
    double v=0;for(int i=0;i<4;i++)v+=P.a[i][i];
    assert(v>0);return v;
}
double insertion_ratio(Path base,const Path& x){
    if(x.empty())return 1;
    double old=trace(base);base.insert(base.end(),x.begin(),x.end());
    double r=trace(base)/old;
    assert(r>0 && r<=1+1.e-10);
    return r;
}
struct Graph{
    int n;vector<pair<int,int>> edges;vector<vector<int>> adj;
    double rate;
    mt19937_64 rng;
    map<pair<int,int>,Path> tab;
    int visits=0,candidates=0,maxdepth=0;
    double unif(){return (rng()>>11)*0x1p-53;}
    Path propose(){
        int q=poisson_distribution<int>(rate)(rng);
        Path x(q);for(double &y:x)y=unif()*4;
        ++candidates;return x;
    }
    Graph(int l){
        n=l<=3?l:l*l;
        adj.resize(n);
        if(l==2) edges={{0,1}};
        else if(l==3)edges={{0,1},{1,2},{2,0}};
        else for(int i=0;i<n;i++){
            edges.emplace_back(i,(i+l)%n);
            edges.emplace_back(i,(i/l)*l+(i+1)%l);
        }
        for(int i=0;i<int(edges.size());i++){
            auto [u,v]=edges[i];adj[u].push_back(i);adj[v].push_back(i);
        }
        rate=.64/adj[0].size();
    }
    const Path& obtain(int back,int idx,int depth){
        auto key=make_pair(back,idx);
        auto it=tab.find(key);
        if(it!=tab.end())return it->second;
        visits++;maxdepth=max(depth,maxdepth);
        Path x=propose();
        if(!x.empty()){
            auto [u,v]=edges[idx];Path A,B;
            for(int i:{u,v})for(int j:adj[i])if(j!=idx){
                const auto &Y=obtain(back+(j>idx),j,depth+1);
                auto &t=i==u?A:B;t.insert(t.end(),Y.begin(),Y.end());
            }
            while(!x.empty() && unif()>=insertion_ratio(A,x)*insertion_ratio(B,x))x=propose();
        }
        return tab.emplace(key,move(x)).first->second;
    }
    void run(int id,int N){
        rng.seed(91273000ULL+1000*n+id);
        visits=candidates=maxdepth=0;
        double P=0,PP=0,SS=0,counts=0;
        int m=edges.size();
        for(int t=0;t<N;t++){
            tab.clear();vector<Path> local(n);
            for(int e=0;e<m;e++){
                const Path& p=obtain(0,e,0);
                counts+=p.size();
                auto [u,v]=edges[e];for(int i:{u,v})local[i].insert(local[i].end(),p.begin(),p.end());
            }
            vector<double> R(n);
            for(int i=0;i<n;i++){R[i]=insertion_ratio(local[i],Path{0.});P+=2*R[i]-1;}
            for(auto [u,v]:edges){
              SS+=R[u]*R[v];PP+=(2*R[u]-1)*(2*R[v]-1);
            }
        }
        cout<<n<<" "<<id<<" "<<N<<" "<<P/(n*N)<<" "<<PP/(m*N)<<" "<<SS/(m*N)<<" "<<counts/(m*N*rate)<<" "<<double(visits)/(m*N)<<" "<<double(candidates)/(m*N)<<" "<<maxdepth<<endl;
    }
};
int main(int argc,char**argv){
    assert(argc==3);ifstream in("spectrum.dat");
    for(auto &w:E){in>>w;Z+=exp(-4*w);}
    for(auto &row:U)for(auto &x:row)in>>x;
    assert(in);cout<<setprecision(15);Graph g(atoi(argv[1]));
    for(int i=0;i<32;i++)g.run(i,atoi(argv[2]));
}
