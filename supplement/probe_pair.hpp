#pragma once
// Two probe worldlines at fixed surrounding block paths. The visible
// occupation histories are ungrouped spin-1/2 paths with constant flip rate.
// Paths use time in [0,1] and at most 100 flips, as in Path::probe().
#include "closed_proposal.hpp"

template<class Interaction>
bool probe_pair(Path& a,Path& b,Interaction interaction){
    static pmr37::Proposal engine({2,2},{{{0,1}},{{1,1}}});
    pmr37::List root{a.state[0]>0,b.state[0]>0},word;
    for(int i=0,j=0;i<a.n || j<b.n;) {
        if(j==b.n || (i<a.n && a.end[i]<b.end[j])){word.push_back(0);++i;}
        else {word.push_back(1);++j;}
    }
    double correction;
    if(!engine.draw(root,word,gen(),correction))return false;
    Path trial[2]{};
    trial[0].state[0]=2*root[0]-1;
    trial[1].state[0]=2*root[1]-1;
    vector<double> times(word.size());
    for(double& t:times)t=u();
    sort(times.begin(),times.end());
    for(size_t k=0;k<word.size();++k){
        Path& p=trial[word[k]];
        if(p.n==100)return false;
        p.end[p.n]=times[k];
        p.state[p.n+1]=-p.state[p.n];
        ++p.n;
    }
    for(auto& p:trial)p.end[p.n]=1.;
    // Ordered uniform time draws contribute q!, cancelling the reverse
    // proposal correction. Keep the flip rates and interaction action.
    double ratio=(int(word.size())-a.n-b.n)*log(beta0*h)
                +interaction(trial[0],trial[1])-interaction(a,b);
    if(log(u())>=ratio)return false;
    a=trial[0];b=trial[1];
    return true;
}
