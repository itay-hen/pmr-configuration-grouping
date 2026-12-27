#pragma once
// Two probe worldlines at fixed surrounding block paths. The visible
// occupation histories are ungrouped spin-1/2 paths with constant flip rate.
// Paths use time in [0,1] and at most 100 flips, as in Path::probe().
#include "spin_half.hpp"

template<class Interaction>
bool probe_pair(Path& a,Path& b,Interaction interaction){
    static thread_local pmr37::SpinHalf engine([]{
        pmr37::SpinModel m(2);
        m.hop({0},-h);
        m.hop({1},-h);
        return m;
    }(),beta0);
    pmr37::List root{a.state[0]>0,b.state[0]>0},word;
    for(int i=0,j=0;i<a.n || j<b.n;) {
        if(j==b.n || (i<a.n && a.end[i]<b.end[j])){word.push_back(0);++i;}
        else {word.push_back(1);++j;}
    }
    double correction;
    if(!engine.draw(root,word,gen(),correction,pmr37::host_move))return false;
    Path trial[2]{};
    trial[0].state[0]=2*root[0]-1;
    trial[1].state[0]=2*root[1]-1;
    auto times=engine.times();
    for(double& t:times)t/=beta0;
    for(size_t k=0;k<word.size();++k){
        Path& p=trial[word[k]];
        if(p.n==100)return false;
        p.end[p.n]=times[k];
        p.state[p.n+1]=-p.state[p.n];
        ++p.n;
    }
    for(auto& p:trial)p.end[p.n]=1.;
    // The physical flip rates and conditional time densities are in
    // the kernel. Only the action of the time-dependent exterior remains.
    double ratio=interaction(trial[0],trial[1])-interaction(a,b);
    if(log(u())>=ratio)return false;
    a=trial[0];b=trial[1];
    return true;
}
