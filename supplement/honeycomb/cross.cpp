#define main bridge_main
#include "bridge.cpp"
#undef main
int main(int argc,char**argv){
    m=2;N=4;L=12;V=atoi(argv[1]);setup();
    int n;double beta;
    while(cin>>beta>>n){
        vector<Mark> M[2];double factor=1;int delta=0;
        for(int i=0;i<n;i++){
            double t;int a,b,h;cin>>t>>a>>b>>h; // a initially occupied, b empty
            M[a/6].push_back({t,a%6,1,bool(h)});
            M[b/6].push_back({t,b%6,0,bool(h)});
            if(h){
                if((delta-(a<6))%2!=0)factor=-factor;
                delta+=a<6?-1:1;
            }
        }
        assert(delta==0);
        for(int f=0;f<2;f++){
            double x=0;
            for(int j=0;j<=4;j++){
                double unused=0;
                x+=block(M[0],beta,j,0,f,unused)*block(M[1],beta,4-j,0,f,unused);
            }
            cout<<setprecision(16)<<x*(f?factor:1)<<" ";
        }
        cout<<endl;
    }
    return 0;
}
