"""Reference random-scan heat bath on identical rational blocks. See README.md.
Each conditional uses the signed prefix algorithm, without proposal rejection.
"""
from conditional import F,Loop,Random
def refresh(B,colors,X,diag,K,beta,state,site,rng,error_bits=32,bits=120):
    # K couples sites with scalar features, with K_ii/2 multiplying X_i^2.
    beta=F(beta); f=[F(x) for x in X]
    cuts={F(0):F(0)}; field=F(0)
    for j,(a,events) in enumerate(state):
        if j==site or K[site][j]==0:continue
        coupling=F(K[site][j])
        field+=coupling*f[a]
        for t,b in events:
            cuts[t]=cuts.get(t,F(0))+coupling*(f[b]-f[a])
            a=b
    times=sorted(cuts)+[beta];dt=[];d=[]
    for lo,hi in zip(times,times[1:]):
        field+=cuts[lo]; dt.append(hi-lo)
        d.append([F(h)+field*x+F(K[site][site])*x*x/2 for h,x in zip(diag,f)])
    Q=Loop(B,colors,dt,d,0).cap_for(error_bits)
    block=Loop(B,colors,dt,d,Q)
    root,events,_=block.sample(rng,bits)
    return root,events
def walk_class(state):
    events=sorted((t,i,b) for i,(_,events) in enumerate(state) for t,b in events)
    assert len(set(t for t,i,b in events))==len(events)
    return tuple(a for a,e in state),tuple((i,b) for t,i,b in events)
def run(B,colors,X,diag,K,beta,steps,seed=43,error_bits=32,bits=120):
    rng=Random(seed);n=len(K)
    assert all(K[i][j]==K[j][i] for i in range(n) for j in range(n))
    # Independent free start. An arbitrary finite initialization is also valid for stationarity.
    zero=[[0]*n for _ in range(n)]
    state=[refresh(B,colors,X,diag,zero,beta,[],i,rng,error_bits,bits) for i in range(n)]
    for _ in range(steps):
        i=rng.randrange(n)
        state[i]=refresh(B,colors,X,diag,K,beta,state,i,rng,error_bits,bits)
    return walk_class(state)
if __name__=='__main__':
    from checks import A
    B=[[F(int(y),10) for y in row] for row in A]
    n=3
    K=[[F(3,100) if abs(i-j)==1 else 0 for i in range(n)] for j in range(n)]
    a,events=run(B,[i//5 for i in range(15)],[-1,0,1],[0]*3,K,F(1),3,error_bits=12,bits=24)
    print("Three-site smoke test. Root",a,"ordered jumps",events)
    end=list(a)
    for i,b in events:
        assert end[i]!=b
        end[i]=b
    assert tuple(end)==a
