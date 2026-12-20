"""Reproduce the numerical examples in the accompanying manuscript.

Python 3, NumPy, SciPy; no downloaded data. This is a deterministic
identity/weight-evaluation benchmark, NOT a Monte Carlo sampler.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
import itertools
import json
import math
import platform
import time
from decimal import Decimal, localcontext
import numpy as np
import scipy
from scipy.linalg import expm, eigvalsh_tridiagonal
from scipy.optimize import minimize
from scipy.sparse import diags
from scipy.sparse.linalg import expm_multiply

I=np.eye(2); X=np.array([[0.,1.],[1.,0.]])
Y=np.array([[0.,-1j],[1j,0.]])
Z=np.diag([1.,-1.])

def op(n, terms):
    out=np.ones((1,1))
    for i in range(n): out=np.kron(out,terms.get(i,I))
    return out

def rot(phi):
    return np.array([[math.cos(phi),-math.sin(phi)],[math.sin(phi),math.cos(phi)]])

def log_positive_dd(energies,beta):
    """log((-1)^q exp(-beta*x)[E0,...,Eq]), using positive sparse action."""
    e=np.asarray(energies,dtype=float); q=len(e)-1
    if q==0: return -beta*e[0]
    shift=float(np.min(e)); diagonal=-q-beta*(e-shift)
    M=diags((diagonal,np.full(q,float(q))),(0,-1),format='csr')
    v=np.zeros(q+1);v[0]=1.
    out=expm_multiply(M,v,traceA=float(diagonal.sum()))[-1]
    if not (out>0 and np.isfinite(out)):
        raise FloatingPointError('scaled exponential entry underflowed')
    return float(q-beta*shift+q*(np.log(beta)-np.log(q))+np.log(out))

def dd_decimal(energies,beta,precision=70):
    """exp(-beta*x)[E0,...,Eq] in decimal arithmetic."""
    with localcontext() as ctx:
        ctx.prec=precision
        b=Decimal(str(beta)); xs=sorted(Decimal(str(e)) for e in energies)
        v=[(-b*x).exp() for x in xs]
        for k in range(1,len(xs)):
            v=[(-b)**k*(-b*xs[i]).exp()/Decimal(math.factorial(k))
               if xs[i+k]==xs[i] else (v[i+1]-v[i])/(xs[i+k]-xs[i])
               for i in range(len(xs)-k)]
        return +v[0]

# ---------------------------------------------------------------- basic
def basic_checks():
    checks=0
    for q in range(0,13,2):
        for start in itertools.product((1,-1),repeat=2):
            total=0
            for word in itertools.product((0,1),repeat=q):
                s,t=start; amp=1
                for f in word:
                    if f: amp *= -3*s*t; t=-t
                    else: amp *= 2
                    s=-s
                if (s,t)==start: total+=amp; checks+=1
            assert total==13**(q//2)
    errors=[]
    for q in (0,2,4,8,16,32):
        e=[(3*j*j+7*j)%11-5 for j in range(q+1)]
        v=float(dd_decimal(e,1.3))
        errors.append(abs(log_positive_dd(e,1.3)-np.log(abs(v))))
    assert max(errors)<1e-10
    H=np.kron(Z,I)+np.kron(X,I)+np.kron(Y,Y).real
    assert np.allclose(H@H,3*np.eye(4))
    Ha=H.copy(); mask=~np.eye(4,dtype=bool);Ha[mask]=-np.abs(Ha[mask])
    signs=[]
    for beta in (1.,2.,5.,10.):
        ratio=np.exp(-beta*np.linalg.eigvalsh(H)).sum()/np.exp(-beta*np.linalg.eigvalsh(Ha)).sum()
        pred=2*np.cosh(beta*np.sqrt(3))/(np.cosh(beta*np.sqrt(5))+np.cosh(beta))
        assert np.isclose(ratio,pred,rtol=1e-12)
        signs.append(dict(beta=beta,sign=float(ratio),log10_sign=float(np.log10(ratio))))
    return dict(closed_words=checks,max_log_dd_error=max(errors),signs=signs)

# ------------------------------------------- Theorem 1, disjoint partners
def group_weight_identity():
    beta=1.1; h=[0.4,-0.9]; J=0.65; a=[1.1,0.7]; b=[0.5,1.3]
    rho=[math.hypot(a[i],b[i]) for i in range(2)]
    phys=[0,2]; part=[1,3]; n=4          # qubit order (1, 1bar, 2, 2bar)
    D=sum(h[i]*op(n,{phys[i]:Z}) for i in range(2))+J*op(n,{phys[0]:Z,phys[1]:Z})
    V=[a[i]*op(n,{phys[i]:X})+b[i]*op(n,{phys[i]:Y,part[i]:Y}).real for i in range(2)]
    H=D+V[0]+V[1]; E=np.diag(D).real
    mX=[1<<(n-1-phys[i]) for i in range(2)]
    mY=[mX[i]|(1<<(n-1-part[i])) for i in range(2)]
    worst=0.; rows=[]
    for word in ((0,0),(0,1,1,0),(0,1,0,1),(1,1,0,0,1,1),(0,0,0,1,1,0)):
        for z0 in (0b0110,0b1011):
            with localcontext() as ctx:
                ctx.prec=60; total=Decimal(0); closed=0
                for flavours in itertools.product((0,1),repeat=len(word)):
                    z=z0; es=[E[z]]; amp=Decimal(1)
                    for blk,f in zip(word,flavours):
                        m=mY[blk] if f else mX[blk]
                        amp*=Decimal(repr(float(H[z^m,z]))); z^=m; es.append(E[z])
                    if z==z0:
                        total+=amp*dd_decimal(es,beta); closed+=1
                z=z0; nodes=[E[z]]
                for blk in word: z^=mX[blk]; nodes.append(E[z])
                pred=Decimal(1)
                for i in range(2): pred*=Decimal(repr(rho[i]))**word.count(i)
                pred*=dd_decimal(nodes,beta)
            assert closed==2**(len(word)-len(set(word)))
            assert total>0
            rel=abs(float((total-pred)/pred)); worst=max(worst,rel)
            rows.append(dict(word=list(word),start=f'{z0:04b}',closed_flavour_words=closed,
                             enumerated=float(total),theorem=float(pred),relative_error=rel))
    zH=float(np.exp(-beta*np.linalg.eigvalsh(H)).sum())
    Heff=(h[0]*op(2,{0:Z})+h[1]*op(2,{1:Z})+J*op(2,{0:Z,1:Z})
          -rho[0]*op(2,{0:X})-rho[1]*op(2,{1:X}))
    zE=float(np.exp(-beta*np.linalg.eigvalsh(Heff)).sum())
    return dict(groups=rows,max_relative_error=worst,
                Z_H=zH,four_Z_eff=4*zE,ratio=zH/(4*zE))

# ------------------------------------------------ shared hidden involution
def shared_partner():
    """One hidden spin shared by every block: Q_i = Y_h for all i."""
    rows=[]
    rng=np.random.default_rng(1)
    for n in (2,3,4):
        aa=rng.uniform(.3,2,n); bb=rng.uniform(.3,2,n); hh=rng.uniform(-2,2,n)
        JJ=rng.uniform(-2,2,n-1); rho=np.hypot(aa,bb); N=n+1
        H=sum(hh[i]*op(N,{i:Z}) for i in range(n))
        H=H+sum(JJ[i]*op(N,{i:Z,i+1:Z}) for i in range(n-1))
        H=H+sum(aa[i]*op(N,{i:X})+bb[i]*op(N,{i:Y,n:Y}).real for i in range(n))
        He=(sum(hh[i]*op(n,{i:Z}) for i in range(n))
            +sum(JJ[i]*op(n,{i:Z,i+1:Z}) for i in range(n-1))
            -sum(rho[i]*op(n,{i:X}) for i in range(n)))
        err=float(np.max(np.abs(np.linalg.eigvalsh(H)-np.repeat(np.linalg.eigvalsh(He),2))))
        assert err<1e-10
        Q=op(N,{n:Y})                       # the conserved hidden involution
        assert np.allclose(H@Q,Q@H) and np.allclose(Q@Q,np.eye(2**N))
        rows.append(dict(visible=n,spectrum_error=err))
    # term-by-term group weight for an interacting three-visible-spin instance
    n=3; N=4; beta=1.3
    hh=[0.5,-0.7,0.3]; JJ=[0.8,-0.6]; aa=[1.,0.6,1.4]; bb=[0.9,1.2,0.5]
    rho=[math.hypot(aa[i],bb[i]) for i in range(n)]
    D=(sum(hh[i]*op(N,{i:Z}) for i in range(n))
       +sum(JJ[i]*op(N,{i:Z,i+1:Z}) for i in range(n-1)))
    H=D+sum(aa[i]*op(N,{i:X})+bb[i]*op(N,{i:Y,n:Y}).real for i in range(n))
    E=np.diag(D).real
    mX=[1<<(N-1-i) for i in range(n)]; mY=[m|1 for m in mX]
    checked=[]
    for word in ((0,0),(0,1,1,0),(0,1,2,2,1,0),(1,2,1,2)):
        for z0 in (0b0010,0b1101):
            with localcontext() as ctx:
                ctx.prec=60; total=Decimal(0); closed=0
                for fl in itertools.product((0,1),repeat=len(word)):
                    z=z0; es=[E[z]]; amp=Decimal(1)
                    for blk,f in zip(word,fl):
                        m=mY[blk] if f else mX[blk]
                        amp*=Decimal(repr(float(H[z^m,z]))); z^=m; es.append(E[z])
                    if z==z0:
                        total+=amp*dd_decimal(es,beta); closed+=1
                z=z0; nodes=[E[z]]
                for blk in word: z^=mX[blk]; nodes.append(E[z])
                pred=Decimal(1)
                for i in range(n): pred*=Decimal(repr(rho[i]))**word.count(i)
                pred*=dd_decimal(nodes,beta)
            assert closed==2**(len(word)-1)     # one shared partner, not 2^(q-n_act)
            assert total>0
            checked.append(dict(word=list(word),start=f'{z0:04b}',
                closed_flavour_words=closed,relative_error=abs(float((total-pred)/pred))))
    return dict(spectra=rows,groups=checked,
                max_relative_error=max(c['relative_error'] for c in checked))

# ------------------------------------------------------- local curability
def local_curability(restarts=25):
    """Is the family stoquastic under a PRODUCT of single-qubit rotations?

    For decoupled blocks an explicit witness is constructed, so no search is
    needed. For coupled blocks the minimum of a non-stoquasticity measure is
    estimated by repeated local optimization, which is evidence, not proof."""
    from scipy.spatial.transform import Rotation
    def su2(R):
        q=Rotation.from_matrix(R).as_quat()          # (x, y, z, w)
        return q[3]*I-1j*(q[0]*X+q[1]*Y+q[2]*Z)
    def frame(v):                                    # R v = z, R y = x
        vh=v/np.linalg.norm(v); e1=np.array([0.,1.,0.])
        return (np.outer([1.,0.,0.],e1)+np.outer([0.,1.,0.],np.cross(vh,e1))
                +np.outer([0.,0.,1.],vh))
    def nu(H):
        off=H[~np.eye(len(H),dtype=bool)]
        return float(np.sum(np.maximum(0,off.real)**2)+np.sum(off.imag**2))
    def wit(blocks):
        U=np.ones((1,1))
        for h,a,b in blocks:
            U=np.kron(np.kron(U,su2(frame(np.array([a,0.,h])))),
                      su2(Rotation.from_euler('z',90,degrees=True).as_matrix()))
        return U
    def assemble(blocks,J=0.):
        n=2*len(blocks); H=np.zeros((2**n,2**n),complex)
        for k,(h,a,b) in enumerate(blocks):
            H+=h*op(n,{2*k:Z})+a*op(n,{2*k:X})+b*op(n,{2*k:Y,2*k+1:Y})
        if J: H+=J*op(n,{0:Z,2:Z})
        return H
    one=[(1.,1.,1.)]; two=[(0.4,1.1,0.5),(-0.9,0.7,1.3)]
    out=dict(one_block_witness=nu(wit(one)@assemble(one)@wit(one).conj().T),
             decoupled_witness=nu(wit(two)@assemble(two)@wit(two).conj().T))
    Hc=assemble(two,0.65)
    out['coupled_same_witness']=nu(wit(two)@Hc@wit(two).conj().T)
    def su2p(p):
        a,b,c=p
        return (np.array([[math.cos(a/2),-math.sin(a/2)],[math.sin(a/2),math.cos(a/2)]])
                @np.diag([np.exp(-1j*b/2),np.exp(1j*b/2)])
                @np.array([[math.cos(c/2),-math.sin(c/2)],[math.sin(c/2),math.cos(c/2)]]))
    def obj(p,H,n):
        U=np.ones((1,1))
        for k in range(n): U=np.kron(U,su2p(p[3*k:3*k+3]))
        return nu(U@H@U.conj().T)
    rg=np.random.default_rng(2); bv=np.inf
    for _ in range(restarts):
        r=minimize(obj,rg.uniform(0,2*np.pi,12),args=(Hc,4),method='Powell',
                   options=dict(maxiter=6000,ftol=1e-13,xtol=1e-10))
        bv=min(bv,r.fun)
    out['coupled_search_minimum']=float(bv); out['restarts']=restarts
    assert out['one_block_witness']<1e-20 and out['decoupled_witness']<1e-20
    assert out['coupled_search_minimum']>1e-2
    return out

# --------------------------------------------------- three-spin evaluators
def block_matrix(word,start,energy,transition,beta,r=2):
    q=len(word); B=np.zeros((r*(q+1),r*(q+1))); x=list(start)
    for j in range(q+1):
        B[r*j:r*j+r,r*j:r*j+r]=np.diag(energy(x))
        if j==q: break
        B[r*j+r:r*j+2*r,r*j:r*j+r]=transition(word[j],x)
        x[int(word[j]!='V')] *= -1 if word[j] in 'VC' else 1
    return expm(-beta*B)

def counterexamples():
    """Three negative grouped weights: fixed endpoints, and two traced."""
    out={}

    # (a) original fixed-endpoint example, D = Z1+Z2+Z3-2 Z2 Z3
    seq=(1,0,0,1,0,0,1,1); beta=4
    Efn=lambda z: z[0]+z[1]+z[2]-2*z[1]*z[2]
    fixed={}
    with localcontext() as ctx:
        ctx.prec=70
        for hidden in (1,-1):
            start=(-1,hidden,1); w=[]
            for fl in itertools.product((0,1),repeat=4):
                s=list(start); it=iter(fl); amp=Decimal(1); es=[Efn(s)]
                for blk in seq:
                    if blk==0:
                        if next(it): amp *= -Decimal('.5')*s[0]*s[1]; s[1]*=-1
                        else: amp*=2
                        s[0]*=-1
                    else: s[2]*=-1
                    es.append(Efn(s))
                if tuple(s)==start: w.append(amp*dd_decimal(es,beta))
            fixed[hidden]=dict(total=sum(w),closed=len(w),
                positive=sum(x for x in w if x>0),negative=sum(x for x in w if x<0))
    B=np.zeros((18,18)); s,u=-1,1
    for j in range(9):
        B[2*j:2*j+2,2*j:2*j+2]=np.diag([s+t+u-2*t*u for t in (1,-1)])
        if j==8: break
        B[2*j+2:2*j+4,2*j:2*j+2]=np.array([[2.,.5*s],[-.5*s,2.]]) if seq[j]==0 else I
        if seq[j]==0: s=-s
        else: u=-u
    G=expm(-beta*B)
    assert fixed[1]['total']<0 and fixed[1]['total']+fixed[-1]['total']>0
    assert np.isclose(G[16,0],float(fixed[1]['total']),rtol=1e-10)
    out['fixed_endpoint']=dict(
        fixed_plus=str(fixed[1]['total']),fixed_minus=float(fixed[-1]['total']),
        traced=str(fixed[1]['total']+fixed[-1]['total']),
        positive_part=float(fixed[1]['positive']),negative_part=float(fixed[1]['negative']),
        relative_error=abs(float(G[16,0])-float(fixed[1]['total']))/abs(float(fixed[1]['total'])))

    # (b) single-driver traced counterexample and (c) two-driver traced one
    def traced(word,start,Efn,amp_of,masks,beta,ndrive):
        tot=Decimal(0); pos=Decimal(0); neg=Decimal(0); closed=0; cyc=Decimal(0)
        ends={}
        with localcontext() as ctx:
            ctx.prec=70
            for t0 in (1,-1):
                ends[t0]=Decimal(0)
                st=(start[0],t0,start[1])
                for fl in itertools.product((0,1),repeat=ndrive):
                    s=list(st); it=iter(fl); amp=Decimal(1); es=[Efn(s)]
                    for blk in word:
                        a,m=amp_of(blk,s,it)
                        amp*=a
                        for k in m: s[k]*=-1
                        es.append(Efn(s))
                    if tuple(s)==st:
                        closed+=1
                        w=amp*dd_decimal(es,beta)
                        tot+=w; ends[t0]+=w
                        pos+=max(w,Decimal(0)); neg+=min(w,Decimal(0))
                        cyc+=-Decimal(str(beta))*amp*dd_decimal(es[:-1],beta)
        return tot,pos,neg,closed,cyc,ends

    # (b) D = 3Z1 + 2Z1Z2 + 3Z1Z3 + 3Z2Z3, V = X1 + Y1Y2, C = X3
    E_b=lambda s: 3*s[0]+2*s[0]*s[1]+3*s[0]*s[2]+3*s[1]*s[2]
    def amp_b(blk,s,it):
        if blk=='V':
            if next(it): return -Decimal(1)*s[0]*s[1],(0,1)
            return Decimal(1),(0,)
        return Decimal(1),(2,)
    word_b='VVVVCVCV'
    tb,pb,nb,cb,cyb,eb=traced(word_b,(1,-1),E_b,amp_b,None,6,word_b.count('V'))
    q=len(word_b); B=np.zeros((2*(q+1),2*(q+1))); s,u=1,-1
    for j in range(q+1):
        B[2*j:2*j+2,2*j:2*j+2]=np.diag([3*s+2*s*t+3*s*u+3*t*u for t in (1,-1)])
        if j==q: break
        B[2*j+2:2*j+4,2*j:2*j+2]=np.array([[1.,s],[-s,1.]]) if word_b[j]=='V' else I
        if word_b[j]=='V': s=-s
        else: u=-u
    G=expm(-6*B)
    assert tb<0
    assert np.isclose(G[2*q,0]+G[2*q+1,1],float(tb),rtol=1e-9)
    out['single_driver']=dict(word=word_b,closed_flavour_words=cb,traced=str(tb),
        fixed_plus=float(eb[1]),fixed_minus=float(eb[-1]),
        positive_part=float(pb),negative_part=float(nb),
        cancellation_ratio=float(pb-nb)/abs(float(tb)),
        matrix_traced=float(G[2*q,0]+G[2*q+1,1]),cyclic=str(cyb))

    # (c) D = Z2 + 2Z1Z2 - 2Z2Z3, V1 = X1 + 2Y1Y2, V3 = X3 + 2Y3Y2
    E_c=lambda s: s[1]+2*s[0]*s[1]-2*s[1]*s[2]
    def amp_c(blk,s,it):
        k=0 if blk=='1' else 2
        if next(it): return -Decimal(2)*s[k]*s[1],(k,1)
        return Decimal(1),(k,)
    word_c='111313'
    tc,pc,nc,cc,cyc,ec=traced(word_c,(-1,1),E_c,amp_c,None,4,len(word_c))
    q=len(word_c); B=np.zeros((2*(q+1),2*(q+1))); s,u=-1,1
    for j in range(q+1):
        B[2*j:2*j+2,2*j:2*j+2]=np.diag([t+2*s*t-2*t*u for t in (1,-1)])
        if j==q: break
        c=s if word_c[j]=='1' else u
        B[2*j+2:2*j+4,2*j:2*j+2]=np.array([[1.,2*c],[-2*c,1.]])
        if word_c[j]=='1': s=-s
        else: u=-u
    G=expm(-4*B)
    assert tc<0
    assert np.isclose(G[2*q,0]+G[2*q+1,1],float(tc),rtol=1e-9)
    n3=3
    Hc=(op(n3,{1:Z})+2*op(n3,{0:Z,1:Z})-2*op(n3,{1:Z,2:Z})
        +op(n3,{0:X})+2*op(n3,{0:Y,1:Y}).real+op(n3,{2:X})+2*op(n3,{2:Y,1:Y}).real)
    Ha=Hc.copy(); mk=~np.eye(8,dtype=bool); Ha[mk]=-np.abs(Ha[mk])
    out['two_driver']=dict(word=word_c,closed_flavour_words=cc,traced=str(tc),
        fixed_plus=float(ec[1]),fixed_minus=float(ec[-1]),
        positive_part=float(pc),negative_part=float(nc),
        cancellation_ratio=float(pc-nc)/abs(float(tc)),
        matrix_traced=float(G[2*q,0]+G[2*q+1,1]),cyclic=str(cyc),
        model_average_sign=[dict(beta=bb,sign=float(
            np.exp(-bb*np.linalg.eigvalsh(Hc)).sum()/np.exp(-bb*np.linalg.eigvalsh(Ha)).sum()))
            for bb in (1.,2.,4.)])
    return out

def cyclic_identity():
    """sum_j f[E_0..E_{q-1},E_j] = -beta f[E_0..E_{q-1}]."""
    rng=np.random.default_rng(5); errs=[]
    for _ in range(6):
        nodes=list(np.round(rng.uniform(-4,4,5),6)); beta=1.7
        with localcontext() as ctx:
            ctx.prec=60
            lhs=sum(dd_decimal(nodes+[x],beta) for x in nodes)
            rhs=-Decimal(str(beta))*dd_decimal(nodes,beta)
        errs.append(abs(float((lhs-rhs)/rhs)))
    assert max(errs)<1e-40
    return dict(trials=len(errs),max_relative_error=max(errs))

# --------------------------------------- positivity with unequal energies
def sign_definite_positivity(beta=3.,qmax=8):
    """H = d(Z) + g(Z)Z_h + a X_1 + b Y_1 Y_h + c X_2, one hidden spin."""
    d=lambda x:0.; g=lambda x: 2-2*x[0]+3*x[1]
    a=b=c=1.; th=math.atan2(b,a); K=np.diag([1.,-1.])
    F=lambda s: np.eye(2) if s==1 else rot(th)
    words=[]
    for q in range(2,qmax+1):
        for w in itertools.product('V1',repeat=q):
            if w.count('V')%2==0 and w.count('1')%2==0: words.append(''.join(w))
    worst_off=-np.inf; mn=np.inf; count=0; maxdiff=0.
    for w in words:
        for st in itertools.product((1,-1),repeat=2):
            q=len(w); x=list(st)
            B=np.zeros((2*(q+1),2*(q+1))); S=np.zeros_like(B)
            for j in range(q+1):
                B[2*j:2*j+2,2*j:2*j+2]=np.diag([d(x)+g(x)*t for t in (1,-1)])
                S[2*j:2*j+2,2*j:2*j+2]=((-1)**j)*K@F(x[0])
                if j==q: break
                if w[j]=='V':
                    s=x[0]; B[2*j+2:2*j+4,2*j:2*j+2]=[[a,b*s],[-b*s,a]]; x[0]*=-1
                else:
                    B[2*j+2:2*j+4,2*j:2*j+2]=c*np.eye(2); x[1]*=-1
            assert np.allclose(S[:2,:2],S[-2:,-2:])
            Bt=S@B@np.linalg.inv(S)
            worst_off=max(worst_off,float((Bt-np.diag(np.diag(Bt))).max()))
            G=expm(-beta*B); Gt=expm(-beta*Bt)
            tr=float(G[2*q,0]+G[2*q+1,1]); trt=float(Gt[2*q,0]+Gt[2*q+1,1])
            maxdiff=max(maxdiff,abs(tr-trt)/abs(tr)); mn=min(mn,tr); count+=1
    assert worst_off<1e-12 and mn>0
    # the same construction applied to the single-driver counterexample
    d2=lambda x:3*x[0]; g2=lambda x: 2*x[0]+3*x[1]
    x=[1,-1]; q=8; w='VVVVCVCV'; B=np.zeros((2*(q+1),2*(q+1))); S=np.zeros_like(B)
    for j in range(q+1):
        B[2*j:2*j+2,2*j:2*j+2]=np.diag([d2(x)+g2(x)*t for t in (1,-1)])
        S[2*j:2*j+2,2*j:2*j+2]=((-1)**j)*K@F(x[0])
        if j==q: break
        if w[j]=='V':
            s=x[0]; B[2*j+2:2*j+4,2*j:2*j+2]=[[1.,s],[-s,1.]]; x[0]*=-1
        else:
            B[2*j+2:2*j+4,2*j:2*j+2]=np.eye(2); x[1]*=-1
    Bt=S@B@np.linalg.inv(S)
    failing=float((Bt-np.diag(np.diag(Bt))).max())
    assert failing>0
    # several drivers: phi(x) = c0 - sum_i theta_i x_i / 2
    multi=[]
    for gdef,label in ((lambda x:x[0]+x[1],'g=s+u'),(lambda x:-(x[0]+x[1]),'g=-(s+u)'),
                       (lambda x:1+2*x[0]-2*x[1],'g=1+2s-2u')):
        th2=[math.atan2(1.,1.)]*2; c0=0.
        prod=[gdef(list(x))*math.sin(2*c0-sum(th2[i]*x[i] for i in range(2)))
              for x in itertools.product((1,-1),repeat=2)]
        one_sign=all(p>=-1e-12 for p in prod) or all(p<=1e-12 for p in prod)
        best=np.inf; low=np.inf
        for eps in (0,1):
            Ke=np.diag([1.,-1.]) if eps else np.eye(2)
            off=-np.inf
            for q in (2,4,6):
                for w in itertools.product('01',repeat=q):
                    w=''.join(w)
                    if any(w.count(s)%2 for s in '01'): continue
                    for st in itertools.product((1,-1),repeat=2):
                        x=list(st); B=np.zeros((2*(q+1),2*(q+1))); S=np.zeros_like(B)
                        phi=lambda xx: c0-sum(th2[i]*xx[i] for i in range(2))/2
                        for j in range(q+1):
                            B[2*j:2*j+2,2*j:2*j+2]=np.diag(
                                [0.5*x[0]*x[1]+gdef(x)*t for t in (1,-1)])
                            S[2*j:2*j+2,2*j:2*j+2]=((-1)**j)*Ke@rot(phi(x))
                            if j==q: break
                            k=int(w[j]); s=x[k]
                            B[2*j+2:2*j+4,2*j:2*j+2]=[[1.,s],[-s,1.]]; x[k]*=-1
                        Bt=S@B@np.linalg.inv(S)
                        off=max(off,float((Bt-np.diag(np.diag(Bt))).max()))
                        G=expm(-beta*B); low=min(low,float(G[2*q,0]+G[2*q+1,1]))
            best=min(best,off)
        assert (best<1e-12)==one_sign
        multi.append(dict(case=label,products=[round(p,6) for p in prod],
                          one_sign=one_sign,best_max_offdiagonal=best,min_traced=low))
    return dict(groups=count,min_traced=mn,max_offdiagonal=worst_off,
                trace_preserved_max_error=maxdiff,failing_example_offdiagonal=failing,
                several_drivers=multi)

# ------------------------------------------- product-basis VGP cure
def vgp_cure():
    """A product of single-qubit rotations makes the PMR weights positive,
    even though it cannot make the Hamiltonian stoquastic."""
    h=[0.4,-0.9]; a=[1.1,0.7]; b=[0.5,1.3]; J=0.65; n=4
    H=(h[0]*op(n,{0:Z})+h[1]*op(n,{2:Z})+J*op(n,{0:Z,2:Z})
       +a[0]*op(n,{0:X})+b[0]*op(n,{0:Y,1:Y})
       +a[1]*op(n,{2:X})+b[1]*op(n,{2:Y,3:Y}))
    u=expm(-1j*(math.pi/4)*X)                    # single-qubit rotation Y -> Z
    U=np.kron(np.kron(I,u),np.kron(I,u))
    Hp=U@H@U.conj().T
    target=(h[0]*op(n,{0:Z})+h[1]*op(n,{2:Z})+J*op(n,{0:Z,2:Z})
            +a[0]*op(n,{0:X})+b[0]*op(n,{0:Y,1:Z})
            +a[1]*op(n,{2:X})+b[1]*op(n,{2:Y,3:Z}))
    assert np.allclose(Hp,target,atol=1e-12)
    off=Hp[~np.eye(16,dtype=bool)]
    stoquastic=bool(np.allclose(off.imag,0) and (off.real<=1e-12).all())
    assert not stoquastic
    terms={}
    for mask in range(1,16):
        col=np.array([Hp[z^mask,z] for z in range(16)])
        if np.abs(col).max()>1e-12: terms[mask]=col
    tested=0; bad=0; low=np.inf
    for q in (2,4,6):
        for word in itertools.product(sorted(terms),repeat=q):
            for z0 in range(16):
                z=z0; amp=1+0j; live=True
                for m in word:
                    v=terms[m][z]
                    if abs(v)<1e-12: live=False; break
                    amp*=v; z^=m
                if live and z==z0:
                    tested+=1; low=min(low,amp.real)
                    if amp.real<-1e-12 or abs(amp.imag)>1e-9: bad+=1
    assert bad==0 and low>0
    return dict(rotated_is_target=True,rotated_stoquastic=stoquastic,
                permutations=sorted(terms),closed_words=tested,
                negative_or_complex=bad,min_amplitude=float(low))

# ------------------------------------------ extensive hidden register
def extensive_chain():
    """H = d(Z) + sum_i [(2-2Z_i+3Z_{i+1})Z_ibar + X_i + Y_i Y_ibar] on a ring."""
    rows=[]
    for L,dc in ((2,0.),(2,0.7),(3,0.7)):
        n=2*L; v=lambda i:2*(i%L); hd=lambda i:2*(i%L)+1
        d=sum((dc*op(n,{v(i):Z,v(i+1):Z}) for i in range(L)),
              start=np.zeros((2**n,2**n),complex))
        H=d.copy(); Hp=d.copy()
        for i in range(L):
            H+=(2*op(n,{hd(i):Z})-2*op(n,{v(i):Z,hd(i):Z})+3*op(n,{v(i+1):Z,hd(i):Z})
                +op(n,{v(i):X})+op(n,{v(i):Y,hd(i):Y}))
            Pp=(np.eye(2**n)+op(n,{v(i):Z}))/2; Pm=(np.eye(2**n)-op(n,{v(i):Z}))/2
            Hp+=(-math.sqrt(2)*op(n,{v(i):X})+3*Pp@op(n,{v(i+1):Z,hd(i):Z})
                 -Pm@(4*op(n,{hd(i):X})+3*op(n,{v(i+1):Z,hd(i):X})))
        U=np.eye(2**n,dtype=complex)
        for i in range(L):
            Pm=(np.eye(2**n)-op(n,{v(i):Z}))/2
            U=expm(-1j*(math.pi/4)*Pm@op(n,{hd(i):Y}))@U
        for i in range(L): U=op(n,{hd(i):Z})@op(n,{v(i):Z})@U
        off=Hp[~np.eye(2**n,dtype=bool)]
        stoq=bool(np.allclose(off.imag,0) and (off.real<=1e-12).all())
        spec=float(np.max(np.abs(np.linalg.eigvalsh(H)-np.linalg.eigvalsh(Hp))))
        conj=float(np.max(np.abs(U@H@U.conj().T-Hp)))
        assert stoq and spec<1e-10 and conj<1e-10
        rows.append(dict(blocks=L,diagonal_coupling=dc,spectrum_error=spec,
                         conjugation_error=conj,transformed_stoquastic=stoq))
    return rows

# --------------------------------------------- cyclic counterexample
def cyclic_counterexample():
    """D = -Z3 + (-1-Z1+Z3)Z2, V1 = 2X1+Y1Y2, V3 = X3+2Y3Y2."""
    E=lambda z: -z[2]+(-1-z[0]+z[2])*z[1]
    word=['V3','V1','V3','V1']; s0,u0=-1,-1
    def sums(beta,prec=70):
        cyc=Decimal(0); rooted=Decimal(0); closed=0
        with localcontext() as ctx:
            ctx.prec=prec
            for t0 in (1,-1):
                st=(s0,t0,u0)
                for fl in itertools.product((0,1),repeat=4):
                    z=list(st); amp=Decimal(1); es=[E(z)]
                    for blk,f in zip(word,fl):
                        if blk=='V1':
                            if f: amp*=-Decimal(1)*z[0]*z[1]; z[1]*=-1
                            else: amp*=2
                            z[0]*=-1
                        else:
                            if f: amp*=-Decimal(2)*z[2]*z[1]; z[1]*=-1
                            z[2]*=-1
                        es.append(E(z))
                    if tuple(z)==st:
                        closed+=1
                        rooted+=amp*dd_decimal(es,beta,prec)
                        cyc+=-Decimal(str(beta))*amp*dd_decimal(es[:-1],beta,prec)
        return cyc,rooted,closed
    def closed_form(b):
        b=float(b)
        return (b/64)*((-56*b**2+412*b-295)*math.exp(2*b)-56*b**2+156*b+281
                       +39*math.exp(-2*b)-25*math.exp(-4*b))
    rows=[]
    for beta in (1,2,4,6,8):
        cyc,rooted,closed=sums(beta)
        rel=abs((float(cyc)-closed_form(beta))/closed_form(beta))
        assert rel<1e-12
        rows.append(dict(beta=beta,W_cyclic=str(cyc)[:34],rooted_traced=float(rooted),
                         closed_form_relative_error=rel))
    cyc8,_,_=sums(8)
    assert cyc8<0
    # independent block evaluator of dimension r*q = 8
    q=len(word); C=np.zeros((2*q,2*q)); x=[s0,1,u0]; Ts=[]
    for j in range(q):
        C[2*j:2*j+2,2*j:2*j+2]=np.diag([E([x[0],t,x[2]]) for t in (1,-1)])
        if word[j]=='V1': T=np.array([[2.,1.*x[0]],[-1.*x[0],2.]]); x[0]*=-1
        else: T=np.array([[1.,2.*x[2]],[-2.*x[2],1.]]); x[2]*=-1
        Ts.append(T)
        if j<q-1: C[2*j+2:2*j+4,2*j:2*j+2]=T
    G=expm(-8.*C)
    blk=G[2*(q-1):2*q,0:2]
    matrix_value=float(-8.*np.trace(Ts[q-1]@blk))
    assert abs(matrix_value-float(cyc8))/abs(float(cyc8))<1e-12
    lo,hi=4.,8.
    for _ in range(60):
        mid=(lo+hi)/2
        if closed_form(mid)>0: lo=mid
        else: hi=mid
    return dict(values=rows,closed_form_beta8=closed_form(8),
                matrix_value_beta8=matrix_value,sign_change_beta=(lo+hi)/2,
                leading_asymptotics='-(7/8) beta^3 exp(2 beta)')

# ---------------------------------- feasibility of the flattening gauge
def gauge_feasibility():
    """|h|+|J| >= sum_j |K_j| is necessary and sufficient for a constant gauge."""
    th=math.pi/4; rows=[]
    def feasible(h,J,K):
        ys=list(itertools.product((1,-1),repeat=len(K)))
        cands=[(th*s+k*math.pi)/2 for s in (1,-1) for k in range(4)]
        cands+=list(np.linspace(0,2*math.pi,2001))
        for c in cands:
            vals=[]
            for s in (1,-1):
                sn=math.sin(2*c-th*s)
                if abs(sn)<1e-12: continue
                vals+=[(h+J*s+sum(K[j]*y[j] for j in range(len(K))))*sn for y in ys]
            if all(v>=-1e-12 for v in vals) or all(v<=1e-12 for v in vals): return True
        return False
    for h,J,K in ((2.,-2.,[3.]),(0.,2.,[3.]),(1.,1.,[1.,1.]),(1.,1.,[1.,1.5]),
                  (3.,1.,[2.,1.5]),(.5,.5,[2.]),(5.,0.,[1.,1.,1.])):
        W=sum(abs(k) for k in K); f=feasible(h,J,K)
        assert f==(abs(h)+abs(J)>=W-1e-12)
        rows.append(dict(h=h,J=J,K=K,bound=abs(h)+abs(J),weight=W,gauge_exists=f))
    return rows

# ------------------------------------------------ the interacting ring
def interacting_ring(lam=3.,dc=-0.7,restarts=15):
    """H_lam = d(Z) + sum_i [(2-2Z_i+3Z_{i+1})Z_ibar + lam X_i + lam Y_i Y_ibar]."""
    def build(L):
        n=2*L; v=lambda i:2*(i%L); hd=lambda i:2*(i%L)+1
        d=sum((dc*op(n,{v(i):Z,v(i+1):Z}) for i in range(L)),
              start=np.zeros((2**n,2**n),complex))
        H=d.copy(); Hp=d.copy()
        for i in range(L):
            H+=(2*op(n,{hd(i):Z})-2*op(n,{v(i):Z,hd(i):Z})+3*op(n,{v(i+1):Z,hd(i):Z})
                +lam*op(n,{v(i):X})+lam*op(n,{v(i):Y,hd(i):Y}))
            Pp=(np.eye(2**n)+op(n,{v(i):Z}))/2; Pm=(np.eye(2**n)-op(n,{v(i):Z}))/2
            Hp+=(-math.sqrt(2)*lam*op(n,{v(i):X})+3*Pp@op(n,{v(i+1):Z,hd(i):Z})
                 -Pm@(4*op(n,{hd(i):X})+3*op(n,{v(i+1):Z,hd(i):X})))
        return H,Hp,n
    def build2(lm,dcc):
        n=4; v=lambda i:2*(i%2); hd=lambda i:2*(i%2)+1
        Hm=sum((dcc*op(n,{v(i):Z,v(i+1):Z}) for i in range(2)),
               start=np.zeros((16,16),complex))
        for i in range(2):
            Hm+=(2*op(n,{hd(i):Z})-2*op(n,{v(i):Z,hd(i):Z})+3*op(n,{v(i+1):Z,hd(i):Z})
                 +lm*op(n,{v(i):X})+lm*op(n,{v(i):Y,hd(i):Y}))
        return Hm
    rows=[]; worst=0.
    for L in (3,4,5):
        H,Hp,n=build(L)
        Ha=H.copy(); m=~np.eye(2**n,dtype=bool); Ha[m]=-np.abs(Ha[m])
        v=lambda i:2*(i%L); hd=lambda i:2*(i%L)+1
        Hformula=(np.diag(np.diag(H)).real
                  -lam*sum((op(n,{v(i):X})+op(n,{v(i):X,hd(i):X}) for i in range(L)),
                           start=np.zeros((2**n,2**n),complex)))
        assert np.allclose(Ha,Hformula)
        signs={}
        for beta in (2.,4.):
            signs[beta]=float(np.exp(-beta*np.linalg.eigvalsh(H)).sum()
                              /np.exp(-beta*np.linalg.eigvalsh(Ha)).sum())
        err=float(np.max(np.abs(np.linalg.eigvalsh(H)-np.linalg.eigvalsh(Hp))))
        worst=max(worst,err)
        off=Hp[~np.eye(2**n,dtype=bool)]
        assert np.allclose(off.imag,0) and (off.real<=1e-12).all() and err<1e-10
        rows.append(dict(blocks=L,spins=2*L,sign_beta2=signs[2.],sign_beta4=signs[4.],
                         spectrum_error=err,transformed_stoquastic=True))
    # the negative closed loop A B A B on one block
    H,_,n=build(3); mA=1<<(n-1); mB=mA|(1<<(n-2))
    z=0; amp=1+0j
    for mm in (mA,mB,mA,mB): amp*=H[z^mm,z]; z^=mm
    assert z==0 and abs(amp.real+lam**4)<1e-9 and abs(amp.imag)<1e-12
    # the hidden involution is no longer conserved
    n2=4; H2,_,_=build(2); Q=op(n2,{1:Y})
    conserved=bool(np.allclose(H2@Q,Q@H2))
    assert not conserved
    # product-basis stoquasticity search for the smallest ring
    def su2p(p):
        a,b,c=p
        return (np.array([[math.cos(a/2),-math.sin(a/2)],[math.sin(a/2),math.cos(a/2)]])
                @np.diag([np.exp(-1j*b/2),np.exp(1j*b/2)])
                @np.array([[math.cos(c/2),-math.sin(c/2)],[math.sin(c/2),math.cos(c/2)]]))
    def obj(p,Hm,k):
        U=np.ones((1,1))
        for t in range(k): U=np.kron(U,su2p(p[3*t:3*t+3]))
        Hq=U@Hm@U.conj().T; o=Hq[~np.eye(len(Hm),dtype=bool)]
        return float(np.sum(np.maximum(0,o.real)**2)+np.sum(o.imag**2))
    sweep=[]
    for lm in (0.5,1.,2.,3.):
        rg=np.random.default_rng(0); best=np.inf
        Hs=build2(lm,dc)
        for _ in range(10):
            r=minimize(obj,rg.uniform(0,2*np.pi,12),args=(Hs,4),method='Powell',
                       options=dict(maxiter=5000,ftol=1e-12,xtol=1e-9))
            best=min(best,r.fun)
        assert best>1e-2
        sweep.append(dict(lam=lm,minimum=float(best)))
    best=[e['minimum'] for e in sweep if e['lam']==lam][0]
    return dict(lam=lam,diagonal=dc,rows=rows,max_spectrum_error=worst,
                loop_amplitude=float(amp.real),hidden_involution_conserved=conserved,
                single_qubit_search_minimum=float(best),curability_sweep=sweep,
                restarts=restarts)

# ----------------------------------- marginalization of the hidden flips
def marginal_identity(beta=3.,hmax=50):
    """Tr G equals the sum of transformed-ensemble weights with the same visible word."""
    th=math.pi/4; rho=math.sqrt(2.); c3=1.
    g=lambda s,u: 2-2*s+3*u
    Ep=lambda s,u,t: 3*u*t if s==1 else 0.
    def traceG(word,s0,u0):
        q=len(word); B=np.zeros((2*(q+1),2*(q+1))); s,u=s0,u0
        for j in range(q+1):
            B[2*j:2*j+2,2*j:2*j+2]=np.diag([g(s,u)*t for t in (1,-1)])
            if j==q: break
            if word[j]=='V': B[2*j+2:2*j+4,2*j:2*j+2]=[[1.,1.*s],[-1.*s,1.]]; s=-s
            else: B[2*j+2:2*j+4,2*j:2*j+2]=c3*np.eye(2); u=-u
        G=expm(-beta*B); return float(G[2*q,0]+G[2*q+1,1])
    def tsum(word,s0,u0,hcap):
        q=len(word); tot=0.; nonneg=True
        for h in range(0,hcap+1,2):
            for gaps in itertools.combinations_with_replacement(range(q+1),h):
                seq=[]
                for j in range(q+1):
                    seq+=['h']*gaps.count(j)
                    if j<q: seq.append(word[j])
                for t0 in (1,-1):
                    s,u,t=s0,u0,t0; lg=0.; es=[Ep(s,u,t)]; live=True
                    for st in seq:
                        if st=='h':
                            a=(4+3*u) if s==-1 else 0.
                            if a==0: live=False; break
                            lg+=math.log(a); t=-t
                        elif st=='V': lg+=math.log(rho); s=-s
                        else: lg+=math.log(c3); u=-u
                        es.append(Ep(s,u,t))
                    if live and (s,u,t)==(s0,u0,t0):
                        w=math.exp(lg+log_positive_dd(es,beta))
                        tot+=w; nonneg&=(w>=0)
        return tot,nonneg
    rows=[]
    for word,s0,u0,cap in (('VV',-1,1,hmax),('VV11',1,-1,12)):
        ref=traceG(word,s0,u0); partial=[]
        for hcap in range(0,cap+1,max(2,cap//5)):
            t,nn=tsum(word,s0,u0,hcap); partial.append((hcap,t)); assert nn
        tot,nn=tsum(word,s0,u0,cap)
        assert tot<=ref*(1+1e-12)          # approaches from below
        rel=abs(tot-ref)/abs(ref); assert rel<1e-5
        rows.append(dict(word=word,start=[s0,u0],trace_G=ref,hidden_flip_cap=cap,
                         enumerated=tot,relative_error=rel,all_weights_nonnegative=nn))
    return rows

# --------------------------------------------- interacting hidden layer
def hidden_exchange():
    """Bilayer with direct quantum exchange between hidden spins."""
    def lat(kind):
        return (2,[(0,1)]) if kind=='dimer' else (3,[(0,1),(1,2),(0,2)])
    def build(kind,Jv,De,lam,kap):
        L,E=lat(kind); n=2*L; v=lambda i:2*i; hd=lambda i:2*i+1
        H=np.zeros((2**n,2**n),complex); Hp=np.zeros_like(H)
        for (i,j) in E:
            H+=Jv*op(n,{v(i):Z,v(j):Z})-kap*op(n,{hd(i):X,hd(j):X})
            Hp+=(Jv*op(n,{v(i):Z,v(j):Z})-(kap/2)*op(n,{hd(i):X,hd(j):X})
                 -(kap/2)*op(n,{v(i):Z,v(j):Z,hd(i):Z,hd(j):Z}))
        for i in range(L):
            H+=-De*op(n,{v(i):Z,hd(i):Z})+lam*(op(n,{v(i):X})+op(n,{v(i):Y,hd(i):Y}))
            F=-(De/math.sqrt(2))*np.eye(2**n)
            for (a,b) in E:
                if a==i: F=F+(kap/2)*op(n,{v(b):Z,hd(b):Z})
                if b==i: F=F+(kap/2)*op(n,{v(a):Z,hd(a):Z})
            Hp+=(-(De/math.sqrt(2))*op(n,{v(i):Z,hd(i):Z})
                 -math.sqrt(2)*lam*op(n,{v(i):X})+F@op(n,{hd(i):X}))
        return H,Hp,n,L,E
    def gauged(H,n,L,th):
        v=lambda i:2*i; hd=lambda i:2*i+1; best=None
        for e1 in (1,-1):
            W=np.eye(2**n,dtype=complex)
            for i in range(L):
                W=expm(-1j*e1*(th/2)*op(n,{v(i):Z})@op(n,{hd(i):Y}))@W
            for qv in (0,1):
                for qh in (0,1):
                    U=W.copy()
                    if qv:
                        for i in range(L): U=op(n,{v(i):Z})@U
                    if qh:
                        for i in range(L): U=op(n,{hd(i):Z})@U
                    Hq=U@H@U.conj().T; o=Hq[~np.eye(2**n,dtype=bool)]
                    bad=float(np.max(o.real)) if np.allclose(o.imag,0,atol=1e-10) else 1e9
                    if best is None or bad<best[0]: best=(bad,Hq)
        return best
    rows=[]
    for kind in ('dimer','triangle'):
        Jv,De,lam,kap=0.9,5.,1.3,1.
        H,Hp,n,L,E=build(kind,Jv,De,lam,kap)
        _,Hq=gauged(H,n,L,math.pi/4)
        err=float(np.max(np.abs(Hq-Hp)))
        o=Hp[~np.eye(2**n,dtype=bool)]
        stoq=bool(np.allclose(o.imag,0) and (o.real<=1e-12).all())
        spec=float(np.max(np.abs(np.linalg.eigvalsh(H)-np.linalg.eigvalsh(Hp))))
        zmax=max(sum(1 for e in E if i in e) for i in range(L))
        assert err<1e-12 and stoq and spec<1e-10
        rows.append(dict(lattice=kind,degree=zmax,transform_error=err,
                         spectrum_error=spec,transformed_stoquastic=stoq))
    # the threshold in Delta is sharp
    L,E=lat('triangle'); zmax=2; scan=[]
    for De in (1.40,1.4142,1.42,2.0):
        _,Hp,n,_,_=build('triangle',0.9,De,1.3,1.)
        o=Hp[~np.eye(2**n,dtype=bool)]
        scan.append(dict(Delta=De,stoquastic=bool((o.real<=1e-12).all())))
    assert scan[0]['stoquastic'] is False and scan[2]['stoquastic'] is True
    # negative rung loop
    H,_,n,L,E=build('triangle',0.9,5.,1.3,1.)
    mA=1<<(n-1); mB=mA|(1<<(n-2)); z=0; amp=1+0j
    for m in (mA,mB,mA,mB): amp*=H[z^m,z]; z^=m
    assert z==0 and abs(amp.real+1.3**4)<1e-9
    # anisotropic XYZ hidden exchange: the two sufficient conditions
    def xyz(a,b,Jv,h,De,K,Jx,Jy,Jz):
        n=4; v=lambda i:2*i; hd=lambda i:2*i+1
        H=Jv*op(n,{v(0):Z,v(1):Z})+0j
        for i in (0,1):
            j=1-i
            g=h[i]*np.eye(16)-De[i]*op(n,{v(i):Z})+K[i]*op(n,{v(j):Z})
            H=H+g@op(n,{hd(i):Z})+a*op(n,{v(i):X})+b*op(n,{v(i):Y,hd(i):Y})
        return H-(Jx*op(n,{hd(0):X,hd(1):X})+Jy*op(n,{hd(0):Y,hd(1):Y})
                  +Jz*op(n,{hd(0):Z,hd(1):Z}))
    rng=np.random.default_rng(4); sat=[]; vio=[]
    for _ in range(120):
        a,b=rng.uniform(.3,2,2); rho=math.hypot(a,b); c=a/rho
        Jx=float(rng.uniform(0,2)); Jy=float(rng.uniform(-1,1)); Jz=float(rng.uniform(-1,1))
        h=rng.uniform(-1,1,2); K=rng.uniform(-1,1,2)
        need=[abs(h[i])+abs(K[i])+c*(Jx+abs(Jz)) for i in (0,1)]
        De=np.array([need[i]*rng.uniform(1.01,1.6) for i in (0,1)])
        s=b/rho
        ok=(Jx*c*c-abs(Jz)*s*s>=abs(Jy)-1e-12)
        H=xyz(a,b,float(rng.uniform(-1,1)),h,De,K,Jx,Jy,Jz)
        worst,_=gauged(H,4,2,math.atan2(b,a))
        (sat if ok else vio).append(worst)
    assert max(sat)<1e-12 and max(vio)>1e-2
    # isotropic exchange leaves a positive coefficient 2 J s^2
    iso=[]
    for J in (0.3,1.):
        for (a,b) in ((1.,1.),(1.,0.4)):
            rho=math.hypot(a,b); s=b/rho
            H=xyz(a,b,0.,np.zeros(2),np.array([50.,50.]),np.zeros(2),J,J,J)
            worst,_=gauged(H,4,2,math.atan2(b,a))
            assert abs(worst-2*J*s*s)<1e-9
            iso.append(dict(J=J,a=a,b=b,residual=float(worst),predicted=2*J*s*s))
    return dict(lattices=rows,threshold_scan=scan,loop_amplitude=float(amp.real),
                anisotropic=dict(satisfied=len(sat),worst_satisfied=max(sat),
                                 violated=len(vio),worst_violated=max(vio)),
                isotropic=iso)

# ------------------------------- the visible layer must stay diagonal
def visible_exchange():
    """Adding visible-layer off-diagonal exchange defeats the whole gauge family."""
    def ring(L,gamma,kind,lam=1.,dc=-0.7):
        n=2*L; v=lambda i:2*(i%L); h=lambda i:2*(i%L)+1
        H=sum((dc*op(n,{v(i):Z,v(i+1):Z}) for i in range(L)),
              start=np.zeros((2**n,2**n),complex))
        for i in range(L):
            H+=(2*op(n,{h(i):Z})-2*op(n,{v(i):Z,h(i):Z})+3*op(n,{v(i+1):Z,h(i):Z})
                +lam*op(n,{v(i):X})+lam*op(n,{v(i):Y,h(i):Y}))
            if kind=='XX': H+=gamma*op(n,{v(i):X,v(i+1):X})
            if kind=='XY': H+=gamma*(op(n,{v(i):X,v(i+1):X})+op(n,{v(i):Y,v(i+1):Y}))
        return H,n
    def best(H,n,L,th=math.pi/4,ngrid=49):
        v=lambda i:2*i; h=lambda i:2*i+1; b=None
        for c0 in np.linspace(0,math.pi,ngrid):
            for e in (1,-1):
                W=np.eye(2**n,dtype=complex)
                for i in range(L):
                    W=expm(-1j*(c0*np.eye(2**n)
                        -e*(th/2)*op(n,{v(i):Z}))@op(n,{h(i):Y}))@W
                for qv in (0,1):
                    for qh in (0,1):
                        U=W.copy()
                        if qv:
                            for i in range(L): U=op(n,{v(i):Z})@U
                        if qh:
                            for i in range(L): U=op(n,{h(i):Z})@U
                        o=(U@H@U.conj().T)[~np.eye(2**n,dtype=bool)]
                        sc=(float(np.max(np.abs(o.imag))),float(np.max(o.real)))
                        if b is None or sc<b: b=sc
        return b
    rows=[]
    H,n=ring(3,0.,None); im,po=best(H,n,3)
    assert im<1e-9 and po<1e-9
    rows.append(dict(kind='none',gamma=0.,max_imag=im,max_real=po))
    cs=math.sin(math.pi/4)*math.cos(math.pi/4)
    for kind in ('XX','XY'):
        for g in (-0.3,-0.05,0.05,0.3):
            H,n=ring(3,g,kind); im,po=best(H,n,3)
            assert im<1e-9 and po>1e-9
            rows.append(dict(kind=kind,gamma=g,max_imag=im,max_real=po,
                             predicted=abs(g)*cs*(2 if kind=='XY' else 1)))
    for r in rows[1:]:
        assert abs(r['max_real']-r['predicted'])<1e-9
    return dict(rows=rows,sin_cos=cs)

# --------------------------------------------------------- figure data
def figure_data():
    """Data plotted in the figures, printed so the curves can be regenerated."""
    from scipy.special import logsumexp
    def ring(L,lam=3.,dc=-0.7):
        n=2*L; v=lambda i:2*(i%L); h=lambda i:2*(i%L)+1
        H=sum((dc*op(n,{v(i):Z,v(i+1):Z}) for i in range(L)),
              start=np.zeros((2**n,2**n),complex))
        for i in range(L):
            H+=(2*op(n,{h(i):Z})-2*op(n,{v(i):Z,h(i):Z})+3*op(n,{v(i+1):Z,h(i):Z})
                +lam*op(n,{v(i):X})+lam*op(n,{v(i):Y,h(i):Y}))
        return H,n
    sign={}
    for L in (3,4,5):
        H,n=ring(L); Ha=H.copy(); m=~np.eye(2**n,dtype=bool); Ha[m]=-np.abs(Ha[m])
        e=np.linalg.eigvalsh(H); ea=np.linalg.eigvalsh(Ha)
        sign[L]=[(round(float(b),2),round(float((logsumexp(-b*e)-logsumexp(-b*ea))
                  /math.log(10)),6)) for b in np.arange(.25,6.001,.25)]
    W=lambda b:(b/64)*((-56*b**2+412*b-295)*math.exp(2*b)-56*b**2+156*b+281
                       +39*math.exp(-2*b)-25*math.exp(-4*b))
    cyc=[(round(float(b),2),round(W(b)/(b**3*math.exp(2*b)),6))
         for b in np.arange(.5,20.001,.5)]
    return dict(ring_log10_sign=sign,cyclic_scaled=cyc,cyclic_asymptote=-7/8)


# --------------------------------- bipartite witness vs odd-cycle no-go
def bipartite_witness(restarts=10):
    """Delta >= lambda: bipartite visible graphs admit an explicit product cure."""
    def build(sites,edges,Jv,De,lam,kap):
        n=2*sites; v=lambda i:2*i; hd=lambda i:2*i+1
        H=np.zeros((2**n,2**n),complex)
        for (i,j) in edges:
            H+=Jv*op(n,{v(i):Z,v(j):Z})-kap*op(n,{hd(i):X,hd(j):X})
        for i in range(sites):
            H+=(-De*op(n,{v(i):Z,hd(i):Z})
                +lam*(op(n,{v(i):X})+op(n,{v(i):Y,hd(i):Y})))
        return H,n
    def wit(sites,sgn):
        U=np.ones((1,1))
        for i in range(sites):
            R=expm(-1j*sgn[i]*(math.pi/4)*Y)      # about Y by s_i pi/2
            U=np.kron(np.kron(U,R),R)
        return U
    rows=[]
    for name,s,E,sg,bip in (('dimer',2,[(0,1)],[1,-1],True),
                            ('path3',3,[(0,1),(1,2)],[1,-1,1],True),
                            ('triangle',3,[(0,1),(1,2),(0,2)],[1,-1,1],False)):
        for De,lam in ((5.,1.3),(1.,1.3)):
            H,n=build(s,E,0.9,De,lam,1.)
            U=wit(s,sg); Hp=U@H@U.conj().T
            o=Hp[~np.eye(2**n,dtype=bool)]
            assert np.allclose(o.imag,0,atol=1e-12)
            worst=float(np.max(o.real))
            cured=worst<1e-12
            assert cured == (bip and De>=lam)
            if bip and not cured: assert abs(worst-(lam-De))<1e-12
            if not bip: assert abs(worst-0.9)<1e-12       # the frustrated edge
            rows.append(dict(graph=name,bipartite=bip,Delta=De,lam=lam,
                             max_offdiagonal=worst,cured=cured))
    # corroboration of the odd-cycle no-go by direct search
    def su2p(p):
        a,b,c=p
        return (np.array([[math.cos(a/2),-math.sin(a/2)],[math.sin(a/2),math.cos(a/2)]])
                @np.diag([np.exp(-1j*b/2),np.exp(1j*b/2)])
                @np.array([[math.cos(c/2),-math.sin(c/2)],[math.sin(c/2),math.cos(c/2)]]))
    def obj(p,H,k):
        U=np.ones((1,1))
        for t in range(k): U=np.kron(U,su2p(p[3*t:3*t+3]))
        o=(U@H@U.conj().T)[~np.eye(len(H),dtype=bool)]
        return float(np.sum(np.maximum(0,o.real)**2)+np.sum(o.imag**2))
    H,n=build(3,[(0,1),(1,2),(0,2)],0.9,5.,1.3,1.)
    rg=np.random.default_rng(0); best=np.inf
    for _ in range(restarts):
        r=minimize(obj,rg.uniform(0,2*np.pi,3*n),args=(H,n),method='Powell',
                   options=dict(maxiter=5000,ftol=1e-12,xtol=1e-9))
        best=min(best,r.fun)
    assert best>1e-2
    # average sign of a triangular instance inside the certified region
    from scipy.special import logsumexp
    H,n=build(3,[(0,1),(1,2),(0,2)],0.7,2.,3.,1.)
    Ha=H.copy(); m=~np.eye(2**n,dtype=bool); Ha[m]=-np.abs(Ha[m])
    e=np.linalg.eigvalsh(H); ea=np.linalg.eigvalsh(Ha)
    signs=[dict(beta=b,sign=float(np.exp(logsumexp(-b*e)-logsumexp(-b*ea))))
           for b in (1.,2.,4.)]
    # signed visible couplings: switchability equals the cycle criterion
    def build_signed(sites,edges,Jd,De,lam,kap):
        n=2*sites; v=lambda i:2*i; hd=lambda i:2*i+1
        H=np.zeros((2**n,2**n),complex)
        for (i,j) in edges:
            H+=Jd[(i,j)]*op(n,{v(i):Z,v(j):Z})-kap*op(n,{hd(i):X,hd(j):X})
        for i in range(sites):
            H+=(-De*op(n,{v(i):Z,hd(i):Z})
                +lam*(op(n,{v(i):X})+op(n,{v(i):Y,hd(i):Y})))
        return H,n
    tri=[(0,1),(1,2),(0,2)]; signed=[]
    for lbl,Jd in (('AAA',{(0,1):.9,(1,2):.9,(0,2):.9}),
                   ('AAF',{(0,1):.9,(1,2):.9,(0,2):-.9}),
                   ('FFF',{(0,1):-.9,(1,2):-.9,(0,2):-.9}),
                   ('AFF',{(0,1):.9,(1,2):-.9,(0,2):-.9})):
        cyc=int(np.prod([-np.sign(Jd[e]) for e in tri]))
        sw=None
        for cand in itertools.product((1,-1),repeat=3):
            if all(cand[i]*cand[j]==-int(np.sign(Jd[(i,j)])) for (i,j) in tri):
                sw=list(cand); break
        assert (sw is not None)==(cyc==1)
        worst=None
        if sw is not None:
            H,n=build_signed(3,tri,Jd,5.,1.3,1.); U=wit(3,sw)
            o=(U@H@U.conj().T)[~np.eye(2**n,dtype=bool)]
            worst=float(np.max(o.real)); assert worst<1e-12
        signed.append(dict(case=lbl,cycle_product=cyc,switching=sw,
                           witness_max_offdiagonal=worst))
    # Delta >= lambda is necessary as well as sufficient
    thresh=[]
    for De in (1.5,1.3,1.2,1.0):
        H,n=build_signed(2,[(0,1)],{(0,1):.9},De,1.3,1.)
        rg=np.random.default_rng(0); bb=np.inf
        for _ in range(12):
            r=minimize(obj,rg.uniform(0,2*np.pi,3*n),args=(H,n),method='Powell',
                       options=dict(maxiter=5000,ftol=1e-12,xtol=1e-9))
            bb=min(bb,r.fun)
        assert (bb<1e-12)==(De>=1.3)
        thresh.append(dict(Delta=De,lam=1.3,minimum=float(bb)))
    # the pair condition is necessary and sufficient in its permutation sector
    th=math.pi/4; c2=math.cos(th)**2; s2=math.sin(th)**2; pair=[]
    for Jx,Jy,Jz in ((1.,.2,.3),(1.,.4,.3),(1.,.5,0.),(1.,.26,.5)):
        mx=max(-Jx*c2-Jz*s2*u+Jy*v for u in (1,-1) for v in (1,-1))
        cond=Jx*c2-abs(Jz)*s2>=abs(Jy)-1e-12
        assert cond == (mx<=1e-12)
        pair.append(dict(Jx=Jx,Jy=Jy,Jz=Jz,condition=cond,max_coefficient=mx))
    return dict(witness=rows,triangle_search_minimum=float(best),
                triangle_average_sign=signs,signed_graph=signed,
                rung_threshold=thresh,pair_condition=pair)


# ------------------------------- comparison with a conventional rung basis
def rung_basis_comparison(restarts=6):
    """Our certificate versus the rung eigenbasis and versus any uniform
    two-site basis, on the triangular bilayer."""
    tri=[(0,1),(1,2),(0,2)]; Jv,lam,kap=0.9,1.3,1.0; sites=3
    def build(De):
        n=2*sites; v=lambda i:2*i; hd=lambda i:2*i+1
        H=np.zeros((2**n,2**n),complex)
        for (i,j) in tri:
            H+=Jv*op(n,{v(i):Z,v(j):Z})-kap*op(n,{hd(i):X,hd(j):X})
        for i in range(sites):
            H+=(-De*op(n,{v(i):Z,hd(i):Z})
                +lam*(op(n,{v(i):X})+op(n,{v(i):Y,hd(i):Y})))
        return H,n
    def worst(H):
        o=H[~np.eye(len(H),dtype=bool)]
        if not np.allclose(o.imag,0,atol=1e-9):
            return float(np.sum(np.abs(o.imag)))+1e3
        return float(max(0.,np.max(o.real)))
    def uniform(U,H,n):
        Uf=np.ones((1,1))
        for _ in range(sites): Uf=np.kron(Uf,U)
        return worst(Uf@H@Uf.conj().T)
    # our gauge as a single 4x4 rung unitary (uniform across rungs)
    th=math.pi/4
    cands=[]
    for e in (1,-1):
        G=expm(-1j*e*(th/2)*np.kron(Z,Y))
        for P in (np.eye(4),np.kron(Z,I),np.kron(I,Z),np.kron(Z,Z)):
            cands.append(P@G)
    rows=[]
    for De in (0.5,1.0,1.40,1.42,2.0,5.0,8.0):
        H,n=build(De)
        ours=min(uniform(U4,H,n) for U4 in cands)
        # conventional rung eigenbasis, all orderings and sign choices
        w,V=np.linalg.eigh((-De*np.kron(Z,Z)+lam*np.kron(X,I)
                            +lam*np.kron(Y,Y)).real)
        eig=np.inf
        for perm in itertools.permutations(range(4)):
            for sgn in itertools.product((1,-1),repeat=4):
                Bm=V[:,list(perm)]*np.array(sgn)
                eig=min(eig,uniform(Bm.conj().T,H,n))
                if eig<1e-12: break
            if eig<1e-12: break
        rows.append(dict(Delta=De,in_region=De>=2/math.sqrt(2),
                         ours=ours,rung_eigenbasis=float(eig),
                         rung_gap=float(np.min(np.diff(np.sort(w))))))
    for r in rows:
        assert (r['ours']<1e-12)==r['in_region']
        assert r['rung_eigenbasis']>1e-2
    # arbitrary uniform two-site basis, outside the certified region
    Bas=[]
    for a in range(4):
        for b in range(a+1,4):
            E=np.zeros((4,4),complex); E[a,b]=1; E[b,a]=1; Bas.append(E)
            F=np.zeros((4,4),complex); F[a,b]=-1j; F[b,a]=1j; Bas.append(F)
    for k in range(1,4):
        D=np.zeros((4,4),complex)
        for a in range(k): D[a,a]=1
        D[k,k]=-k; Bas.append(D/math.sqrt(k*(k+1)))
    def nu(p,H,n):
        U=expm(1j*sum(pi*Bi for pi,Bi in zip(p,Bas)))
        Uf=np.ones((1,1))
        for _ in range(sites): Uf=np.kron(Uf,U)
        o=(Uf@H@Uf.conj().T)[~np.eye(len(H),dtype=bool)]
        return float(np.sum(np.maximum(0,o.real)**2)+np.sum(o.imag**2))
    search=[]
    for De in (0.5,1.0):
        H,n=build(De); rg=np.random.default_rng(1); best=np.inf
        for _ in range(restarts):
            r=minimize(nu,rg.uniform(-1.2,1.2,15),args=(H,n),method='Powell',
                       options=dict(maxiter=4000,ftol=1e-13,xtol=1e-10))
            best=min(best,r.fun)
        assert best>1e-2
        search.append(dict(Delta=De,restarts=restarts,best=float(best)))
    # calibration: our own gauge lies in that search space and gives zero
    H,n=build(2.0)
    cal=min(uniform(U4,H,n) for U4 in cands)
    assert cal<1e-12
    return dict(scan=rows,su4_search=search,calibration=float(cal))


# ------------------------------- site-dependent driver angles
def site_dependent_angles(pair_trials=80,both_trials=60):
    """The pair and field conditions with a different angle on every rung."""
    def model(a,b,h,De,K,Jx,Jy,Jz):
        n=4; v=lambda i:2*i; hd=lambda i:2*i+1
        H=np.zeros((16,16),complex)
        for i in (0,1):
            j=1-i
            g=h[i]*np.eye(16)-De[i]*op(n,{v(i):Z})+K[i]*op(n,{v(j):Z})
            H=H+g@op(n,{hd(i):Z})+a[i]*op(n,{v(i):X})+b[i]*op(n,{v(i):Y,hd(i):Y})
        return H-(Jx*op(n,{hd(0):X,hd(1):X})+Jy*op(n,{hd(0):Y,hd(1):Y})
                  +Jz*op(n,{hd(0):Z,hd(1):Z}))
    def gauged(H,th):
        n=4; v=lambda i:2*i; hd=lambda i:2*i+1; best=None
        for e in (1,-1):
            W=np.eye(16,dtype=complex)
            for i in (0,1):
                W=expm(-1j*e*(th[i]/2)*op(n,{v(i):Z})@op(n,{hd(i):Y}))@W
            for qv in (0,1):
                for qh in (0,1):
                    U=W.copy()
                    if qv:
                        for i in (0,1): U=op(n,{v(i):Z})@U
                    if qh:
                        for i in (0,1): U=op(n,{hd(i):Z})@U
                    o=(U@H@U.conj().T)[~np.eye(16,dtype=bool)]
                    sc=(float(np.max(np.abs(o.imag))),float(np.max(o.real)))
                    if best is None or sc<best: best=sc
        return best
    rng=np.random.default_rng(11); mis=0
    for _ in range(pair_trials):
        a=rng.uniform(.4,2,2); b=rng.uniform(.4,2,2)
        th=[math.atan2(b[i],a[i]) for i in (0,1)]
        c=[math.cos(t) for t in th]; s=[math.sin(t) for t in th]
        Jx=float(rng.uniform(0,2)); Jy=float(rng.uniform(-1,1)); Jz=float(rng.uniform(-1,1))
        cond=Jx*c[0]*c[1]>=abs(Jz*s[0]*s[1])+abs(Jy)-1e-12
        H=model(a,b,np.zeros(2),[40.,40.],np.zeros(2),Jx,Jy,Jz)
        im,re=gauged(H,th)
        if (re<1e-10)!=cond: mis+=1
    assert mis==0
    rng=np.random.default_rng(5); sat=0; viol=0; worst=-1.
    for _ in range(both_trials):
        a=rng.uniform(.4,2,2); b=rng.uniform(.4,2,2)
        th=[math.atan2(b[i],a[i]) for i in (0,1)]
        c=[math.cos(t) for t in th]; s=[math.sin(t) for t in th]
        Jx=float(rng.uniform(0,1.5)); Jy=float(rng.uniform(-.6,.6))
        Jz=float(rng.uniform(-.6,.6))
        if not Jx*c[0]*c[1]>=abs(Jz*s[0]*s[1])+abs(Jy): continue
        h=rng.uniform(-1,1,2); K=rng.uniform(-1,1,2)
        need=[abs(h[i])+abs(K[i])+Jx*c[i]*s[1-i]/s[i]+abs(Jz)*c[1-i] for i in (0,1)]
        De=np.array([need[i]*rng.uniform(1.02,1.5) for i in (0,1)])
        H=model(a,b,h,De,K,Jx,Jy,Jz); im,re=gauged(H,th)
        sat+=1; worst=max(worst,re)
        if re>1e-10: viol+=1
    assert viol==0
    return dict(pair_trials=pair_trials,pair_mismatches=mis,
                both_satisfied=sat,both_violations=viol,
                worst_offdiagonal=float(worst))

# ----------------------------- is the certified wedge physically nontrivial?
def kagome_wedge():
    """Bowtie cluster: two triangles sharing a site, so that site has z=4 as on
    kagome. Inside the certified region, are the rungs locked or fluctuating?"""
    sites=5; E=[(0,1),(1,2),(0,2),(2,3),(3,4),(2,4)]
    n=2*sites; v=lambda i:2*i; hd=lambda i:2*i+1
    zmax=max(sum(1 for e in E if i in e) for i in range(sites))
    assert zmax==4
    Rr=np.kron(Z,Z)@expm(1j*(math.pi/8)*np.kron(Z,Y))     # uniform rung gauge
    U=np.ones((1,1))
    for _ in range(sites): U=np.kron(U,Rr)
    def build(J,De,lam,kap):
        H=np.zeros((2**n,2**n),complex)
        for (i,j) in E:
            H+=J*op(n,{v(i):Z,v(j):Z})-kap*op(n,{hd(i):X,hd(j):X})
        for i in range(sites):
            H+=(-De*op(n,{v(i):Z,hd(i):Z})
                +lam*(op(n,{v(i):X})+op(n,{v(i):Y,hd(i):Y})))
        return H
    Pall=np.eye(2**n,dtype=complex)
    for i in range(sites):
        Pall=Pall@((np.eye(2**n)+op(n,{v(i):Z,hd(i):Z}))/2)
    rows=[]
    for J,De,lam,kap in ((2.9,2.9,2.9,1.),(2.9,8.,2.9,1.)):
        H=build(J,De,lam,kap); Hq=U@H@U.conj().T
        o=Hq[~np.eye(2**n,dtype=bool)]
        stoq=bool(np.allclose(o.imag,0,atol=1e-9) and np.max(o.real)<1e-9)
        assert stoq and De>=zmax*kap/math.sqrt(2)
        Ha=H.copy(); m=~np.eye(2**n,dtype=bool); Ha[m]=-np.abs(Ha[m])
        w,V=np.linalg.eigh(H); wa=np.linalg.eigvalsh(Ha)
        for beta in (1.,2.):
            rho=(V*np.exp(-beta*(w-w.min())))@V.conj().T; rho/=np.trace(rho).real
            rows.append(dict(J=J,Delta=De,lam=lam,kappa=kap,beta=beta,
                sign=float(np.exp(np.logaddexp.reduce(-beta*w)
                                  -np.logaddexp.reduce(-beta*wa))),
                lock_corner=float(np.trace(rho@op(n,{v(0):Z,hd(0):Z})).real),
                lock_center=float(np.trace(rho@op(n,{v(2):Z,hd(2):Z})).real),
                all_locked=float(np.trace(rho@Pall).real)))
    return dict(zmax=zmax,bound=zmax/math.sqrt(2),rows=rows)


# ---------------- the rung eigenbasis is not sign-free under any phase choice
def eigenbasis_loops():
    """Closed loops with Phi(C) = -1 in the rung eigenbasis, on the two triangle
    instances of Sec. VII B and on the bowtie of Sec. VII C. Loop amplitude
    products are invariant under eigenvector orderings, signs and phases, so one
    such loop excludes all of them. The obstruction is (-1)^q A(C) < 0, which at
    odd order means A(C) > 0. Among obstructing order-three loops we report one
    whose three amplitudes coincide, which makes the sign arithmetic explicit."""
    cases=[('triangle',[(0,1),(1,2),(0,2)],3,0.9,5.,1.3,1.),
           ('triangle',[(0,1),(1,2),(0,2)],3,0.7,2.,3.,1.),
           ('bowtie',[(0,1),(1,2),(0,2),(2,3),(3,4),(2,4)],5,2.9,2.9,2.9,1.)]
    rows=[]
    for name,E,sites,Jv,De,lam,kap in cases:
        n=2*sites; v=lambda i:2*i; hd=lambda i:2*i+1
        H=np.zeros((2**n,2**n),complex)
        for (i,j) in E:
            H+=Jv*op(n,{v(i):Z,v(j):Z})-kap*op(n,{hd(i):X,hd(j):X})
        for i in range(sites):
            H+=(-De*op(n,{v(i):Z,hd(i):Z})
                +lam*(op(n,{v(i):X})+op(n,{v(i):Y,hd(i):Y})))
        w,V=np.linalg.eigh((-De*np.kron(Z,Z)+lam*np.kron(X,I)
                            +lam*np.kron(Y,Y)).real)
        U=np.ones((1,1))
        for _ in range(sites): U=np.kron(U,V.conj().T)
        Hp=U@H@U.conj().T
        M={}
        for m in range(1,2**n):
            col=np.array([Hp[z^m,z] for z in range(2**n)])
            if np.abs(col).max()>1e-10: M[m]=col
        ks=sorted(M,key=lambda m:-np.abs(M[m]).max())
        best=None
        for a_ in ks:
            for b_ in ks:
                c_=a_^b_
                if c_==0 or c_ not in M: continue
                for z in range(2**n):
                    e=[M[a_][z],M[b_][z^a_],M[c_][z^a_^b_]]
                    if any(abs(x.imag)>1e-9 for x in e): continue
                    r=[float(x.real) for x in e]
                    if max(r)-min(r)>1e-7: continue      # three equal amplitudes
                    p=r[0]*r[1]*r[2]
                    if (-1)**3*p<-1e-9 and (best is None or r[0]>best[1]):
                        best=(p,r[0],(a_,b_,c_),z)
        assert best is not None
        p,el,word,z=best
        assert (-1)**3*p<0                              # Phi(C) = -1
        rows.append(dict(cluster=name,Jv=Jv,Delta=De,lam=lam,kappa=kap,
                         permutations=len(M),order=3,loop=list(word),start=z,
                         element=el,amplitude_product=p,Phi=-1))
    return rows


# ------------------------------------------------------- the worked example
def worked_example():
    """Appendix: two small systems followed from negative weights to positivity."""
    # stage 1: equal multisets, two spins, order four, beta = 1
    beta=1.; E=[1,-1,1,-1,1]
    with localcontext() as ctx:
        ctx.prec=40
        Kc=(Decimal(-1))**(len(E)-1)*dd_decimal(E,beta)
    rows=[]
    for w in itertools.product('AB',repeat=4):
        s,t=1,1; amp=1
        for f in w:
            if f=='B': amp*=-1*s*t; t=-t
            s=-s
        if (s,t)==(1,1): rows.append((''.join(w),amp))
    assert len(rows)==8 and sum(a for _,a in rows)==4
    assert sorted(r for r,a in rows if a<0)==['ABAB','BABA']
    stage1=dict(energy_list=E,kernel=float(Kc),words=rows,
                amplitude_sum=sum(a for _,a in rows),
                group_weight=float(4*Kc))
    # stage 2: unequal multisets, three spins, order four, beta = 3
    beta=3.; g=lambda s,u: 2-2*s+3*u
    def paths(t0):
        out=[]
        with localcontext() as ctx:
            ctx.prec=40
            for w in itertools.product('XY',repeat=4):
                s,u,t=1,1,t0; amp=1; es=[g(s,u)*t]
                for f in w:
                    if f=='Y': amp*=-1*s*t; t=-t
                    s=-s; es.append(g(s,u)*t)
                if (s,u,t)==(1,1,t0):
                    K=(Decimal(-1))**(len(es)-1)*dd_decimal(es,beta)
                    out.append((''.join(w),amp,es,float(K),float(amp*K)))
        return out
    p=paths(1)
    assert len(p)==8
    assert len({tuple(x[2]) for x in p})==8        # ordered lists all distinct
    classes={}
    for w,a,es,K,W in p: classes.setdefault(tuple(sorted(es)),[]).append(w)
    assert len(classes)==6                        # but only six multisets
    shared=sorted(tuple(sorted(v)) for v in classes.values() if len(v)>1)
    assert shared==[('XXYY','YYXX'),('XYXY','YXYX')]
    fixed=sum(x[4] for x in p)
    other=sum(x[4] for x in paths(-1))
    traced=fixed+other
    q=4; B=np.zeros((2*(q+1),2*(q+1))); s,u=1,1
    th=math.pi/4; Kf=np.diag([1.,-1.])
    S=np.zeros_like(B); phi=lambda ss: th/2-th*ss/2
    for j in range(q+1):
        B[2*j:2*j+2,2*j:2*j+2]=np.diag([g(s,u)*t for t in (1,-1)])
        S[2*j:2*j+2,2*j:2*j+2]=((-1)**j)*Kf@rot(phi(s))
        if j==q: break
        B[2*j+2:2*j+4,2*j:2*j+2]=[[1.,1.*s],[-1.*s,1.]]; s=-s
    G=expm(-beta*B); block=float(G[2*q,0]+G[2*q+1,1])
    Bt=S@B@np.linalg.inv(S); off=Bt-np.diag(np.diag(Bt))
    assert abs(block-traced)/abs(traced)<1e-10
    assert np.allclose(S[:2,:2],S[-2:,-2:])
    assert float(off.max())<1e-12
    vals=sorted({round(float(x),6) for x in off[np.abs(off)>1e-9]})
    assert vals==[-7.0,-1.414214]
    stage2=dict(paths=[(a,b,c,d,e) for a,b,c,d,e in p],
                multiset_classes=len(classes),shared_classes=[list(x) for x in shared],
                fixed_endpoint=fixed,other_endpoint=other,
                traced=traced,block_evaluator=block,
                positive_part=sum(x[4] for x in p if x[4]>0),
                negative_part=sum(x[4] for x in p if x[4]<0),
                transformed_offdiagonals=vals,max_offdiagonal=float(off.max()))
    return dict(stage1=stage1,stage2=stage2)


# ------------------- the frustrated Heisenberg bilayer: an exact grouping whose
# ------------------- sign depends on the decomposition
def bilayer_grouping():
    """H0 = the rung term alone, so every H0 energy depends only on which rungs
    are singlet and which are triplet and Lemma 1 factors one kernel out of the
    whole magnetic-label sum.  What remains is the sign of

        (-1)^q Tr[ P_0 V P_{q-1} ... V P_0 ]   and its diagonal entries.

    Reported: the dependence on the constant subtracted from the diagonal bond
    vertices, the absence of any obstruction among histories that use no
    diagonal vertex at all, and the invariance of the traced quantity under every
    skeleton-preserving block similarity."""
    sxh=np.array([[0,.5],[.5,0]]); syh=np.array([[0,-.5j],[.5j,0]]); szh=np.diag([.5,-.5])
    def embed(o,k,n):
        out=np.ones((1,1))
        for i in range(n): out=np.kron(out,o if i==k else I)
        return out
    nr=4; bonds=[(0,1),(1,2),(2,3),(3,0)]; Jperp,Jpar,Jx=1.638,1.,0.520
    n=2*nr
    sp=lambda i,l,a: embed((sxh,syh,szh)[a],2*i+l,n)
    T=[[sp(i,0,a)+sp(i,1,a) for a in range(3)] for i in range(nr)]
    D=[[sp(i,0,a)-sp(i,1,a) for a in range(3)] for i in range(nr)]
    H0=np.zeros((2**n,2**n),complex)
    for i in range(nr):
        H0+=Jperp/2*(sum(T[i][a]@T[i][a] for a in range(3))-1.5*np.eye(2**n))
    r2=1/math.sqrt(2)
    Br=np.array([[0,0,0,1.],[r2,0,r2,0],[-r2,0,r2,0],[0,1.,0,0]])
    Bf=np.ones((1,1))
    for _ in range(nr): Bf=np.kron(Bf,Br)
    H0r=Bf.conj().T@H0@Bf
    Jp=(Jpar+Jx)/2; Jm=(Jpar-Jx)/2
    def potential(extra,Jcross=Jx):
        jp=(Jpar+Jcross)/2; jm=(Jpar-Jcross)/2
        V=np.zeros((4**nr,4**nr),complex)
        for (i,j) in bonds:
            Vb=(jp*sum(T[i][a]@T[j][a] for a in range(3))
                +jm*sum(D[i][a]@D[j][a] for a in range(3)))
            Vb=Bf.conj().T@Vb@Bf
            V+=Vb-(float(np.max(np.diag(Vb).real))+extra)*np.eye(len(Vb))
        return V
    sets={}
    for cfg in itertools.product(range(4),repeat=nr):
        idx=0
        for c in cfg: idx=idx*4+c
        sets.setdefault(tuple(0 if c==0 else 1 for c in cfg),[]).append(idx)
    sets={k:np.array(v) for k,v in sets.items()}
    sks=sorted(sets)
    for sk in sks:                                  # H0 constant on a skeleton
        assert np.ptp(np.diag(H0r).real[sets[sk]])<1e-12
    def scan(V,qmax,strict=False,S=None):
        blocks={}
        for a in sks:
            for b in sks:
                if strict and a==b: continue
                Bm=V[np.ix_(sets[a],sets[b])]
                if np.abs(Bm).max()>1e-12:
                    if S is not None: Bm=S[a]@Bm@np.linalg.inv(S[b])
                    blocks[(a,b)]=Bm
        succ={a:[b for b in sks if (b,a) in blocks] for a in sks}
        fT=None; fF=None; cT=0; worst=0.
        for s0 in sks:
            stack=[(s0,np.eye(len(sets[s0])))]
            for q in range(1,qmax+1):
                new=[]
                for cur,Mp in stack:
                    for nxt in succ[cur]:
                        M2=blocks[(nxt,cur)]@Mp
                        if nxt==s0:
                            t=(-1)**q*np.trace(M2).real
                            if t<-1e-9:
                                cT+=1; worst=min(worst,float(t))
                                if fT is None or q<fT: fT=q
                            d=(-1)**q*np.diag(M2).real
                            if d.min()<-1e-9 and (fF is None or q<fF): fF=q
                        if q<qmax: new.append((nxt,M2))
                stack=new
        return dict(first_traced=fT,first_fixed=fF,traced_count=cT,worst_traced=worst)
    # the fully frustrated limit, where the model is sign-free, carries no obstruction
    free=scan(potential(0.,Jcross=Jpar),6)
    assert free['first_traced'] is None and free['first_fixed'] is None
    # dependence on the constant subtracted from the diagonal vertices
    shifts=[]
    for extra,qm in ((0.,7),(0.5,7),(1.,8),(2.,8)):   # only as deep as the claim needs
        r=scan(potential(extra),qm)
        shifts.append(dict(extra=extra,qmax=qm,**r))
    assert [x['first_traced'] for x in shifts]==[6,7,8,None]
    assert all(x['first_fixed']==5 for x in shifts)
    # histories that never use a diagonal vertex: shift-independent, no obstruction
    strict=scan(potential(0.),8,strict=True)
    assert strict['first_traced'] is None and strict['first_fixed'] is None
    assert scan(potential(7.),6,strict=True)==scan(potential(0.),6,strict=True)
    # the traced quantity is invariant under any skeleton-preserving similarity
    rng=np.random.default_rng(3)
    S={k:rng.normal(size=(len(v),len(v)))+0.4*np.eye(len(v)) for k,v in sets.items()}
    plain=scan(potential(0.),6); sim=scan(potential(0.),6,S=S)
    assert plain['traced_count']==sim['traced_count']
    assert abs(plain['worst_traced']-sim['worst_traced'])<1e-9
    return dict(fully_frustrated=free,shift_scan=shifts,no_diagonal_vertex=strict,
                under_block_similarity=dict(plain=plain,similar=sim))

# ------------------------------------------------------------- benchmarks
def spectra():
    rows=[]
    for n in (1,2,3,4):
        Hp=np.zeros((4**n,4**n),complex);He=np.zeros((2**n,2**n),complex)
        for i in range(n):
            h,a,b=.3+.1*i,1.+.05*i,.7+.03*i
            Hp+=h*op(2*n,{2*i:Z})+a*op(2*n,{2*i:X})+b*op(2*n,{2*i:Y,2*i+1:Y})
            He+=h*op(n,{i:Z})-np.hypot(a,b)*op(n,{i:X})
        for i in range(n-1):
            Hp+=.4*op(2*n,{2*i:Z,2*i+2:Z});He+=.4*op(n,{i:Z,i+1:Z})
        err=float(np.max(np.abs(np.linalg.eigvalsh(Hp)-np.repeat(np.linalg.eigvalsh(He),2**n))))
        assert err<1e-10
        rows.append(dict(blocks=n,total_spins=2*n,error=err))
    return rows

def two_qubit_orders(qmax=10):
    """Appendix F.1 at general order: sign of each closed sequence independent of
    the start, negative counts 2^(q-2)-2^(q/2-1), group sum (a^2+b^2)^(q/2), and
    the in-group cancellation ratio, for generic couplings."""
    A=np.kron(X,I); B=np.kron(Y,Y)
    a,b=0.7,1.3
    rows=[]
    for q in range(2,qmax+1,2):
        ref=None
        for z in range(4):
            signs={}; tot=0.; absum=0.; neg=0
            for w in itertools.product('AB',repeat=q):
                M=np.eye(4,dtype=complex)
                for f in w: M=(A if f=='A' else B)@M
                amp=M[z,z]
                if abs(amp)<1e-12: continue
                assert abs(amp.imag)<1e-12 and abs(abs(amp)-1)<1e-12
                eps=int(np.sign(amp.real)); signs[w]=eps
                nA=w.count('A'); val=eps*a**nA*b**(q-nA)
                tot+=val; absum+=abs(val); neg+=val<0
            if ref is None: ref=signs
            assert signs==ref
            assert len(signs)==2**(q-1)
            assert neg==2**(q-2)-2**(q//2-1)
            assert abs(tot-(a*a+b*b)**(q//2))<1e-9
            ratio=2*(a*a+b*b)**(q//2)/((a+b)**q+(a-b)**q)
            assert abs(tot/absum-ratio)<1e-12
        rows.append(dict(q=q,closed_per_start=2**(q-1),negative=neg,
                         cancellation_ratio=float(ratio)))
    return rows

def square_trajectory(side,q,seed):
    rng=np.random.default_rng(seed);n=side*side
    spins=rng.choice((-1,1),n)
    pairs=rng.integers(0,n,size=q//2);sequence=np.repeat(pairs,2);rng.shuffle(sequence)
    neighbors=[]
    for i in range(n):
        r,c=divmod(i,side)
        neighbors.append((((r+1)%side)*side+c,((r-1)%side)*side+c,
                          r*side+(c+1)%side,r*side+(c-1)%side))
    energy=-sum(int(spins[i])*(int(spins[neighbors[i][0]])+int(spins[neighbors[i][2]]))
                for i in range(n))
    initial=spins.copy();es=[energy]
    for i in sequence:
        energy+=2*int(spins[i])*sum(int(spins[j]) for j in neighbors[i])
        spins[i]*=-1;es.append(energy)
    assert np.array_equal(spins,initial) and energy==es[0]
    return es,int(np.unique(sequence).size)

def square_benchmarks():
    rows=[];side=32;beta=1.;rho=np.hypot(1.,.8)
    for q in (256,1024,4096):
        seed=20260913+q; times=[]
        for repeat in range(3):
            t0=time.perf_counter()
            es,active=square_trajectory(side,q,seed)
            logw=q*np.log(rho)+log_positive_dd(es,beta)
            times.append(time.perf_counter()-t0)
        log_dd=logw-q*np.log(rho)
        center=q*np.log(beta)-math.lgamma(q+1)
        assert center-beta*max(es)-1e-9 <= log_dd <= center-beta*min(es)+1e-9
        if q==256:
            assert abs(log_dd-float(abs(dd_decimal(es,beta,300)).ln()))<1e-10
        rows.append(dict(blocks=side**2,total_spins=2*side**2,q=q,seed=seed,
            active_blocks=active,log2_closed_words=q-active,log_weight=float(logw),
            energy_min=min(es),energy_max=max(es),median_seconds=float(np.median(times))))
    rows.append(dict(mean_order_ceiling=float(beta*side**2*rho)))
    return rows

def chain_thermodynamics():
    rows=[];beta=2.;r=J=1.
    for n in (2,3,4,5,6):
        d=np.full(n,r*r+J*J);d[0]=r*r
        ss=np.sqrt(np.maximum(0,eigvalsh_tridiagonal(d,np.full(n-1,r*J))))
        H=-sum((r*op(n,{i:X}) for i in range(n)),start=np.zeros((2**n,2**n)))
        H-=sum((J*op(n,{i:Z,i+1:Z}) for i in range(n-1)),start=np.zeros_like(H))
        exact=np.logaddexp.reduce(-beta*np.linalg.eigvalsh(H))
        assert np.isclose(exact,np.logaddexp(beta*ss,-beta*ss).sum(),rtol=1e-12)
    for n in (32,512,8192):
        t0=time.perf_counter()
        d=np.full(n,r*r+J*J);d[0]=r*r
        ss=np.sqrt(np.maximum(0,eigvalsh_tridiagonal(d,np.full(n-1,r*J))))
        logz=n*np.log(2.)+np.logaddexp(beta*ss,-beta*ss).sum()
        rows.append(dict(blocks=n,total_spins=2*n,logZ_per_block=float(logz/n),
            energy_per_block=float(-np.sum(ss*np.tanh(beta*ss))/n),
            seconds=time.perf_counter()-t0))
    return rows

# ------------------------------- arrays of spin-orbit double quantum dots
def dqd_offset(tc,EZ,dEZ,eta,chi):
    """Proposition 8: theta=arctan(eta/tc); 2c solves f(-1)=0 (atan2(0,0)=0 covers the
    degenerate case), then c -> c+pi/2 if f(+1)>0."""
    th=math.atan2(eta,tc); h=EZ/2; d=dEZ/2
    f=lambda x,c: (h+d*x)*math.sin(2*c+th*x)+chi*x*math.cos(2*c+th*x)
    c=(th+math.atan2(chi,h-d))/2
    assert abs(f(-1,c))<=1e-12*(1+abs(h)+abs(d)+abs(chi))
    if f(1,c)>0: c+=math.pi/2
    return th,c

def dqd_offset_unitary(N,params):
    U=np.ones((1,1))
    for prm in params:
        th,c=dqd_offset(*prm); u=np.zeros((4,4),complex)
        for x,P in ((1,np.diag([1.,0.])),(-1,np.diag([0.,1.]))):
            u+=np.kron(P,expm(-1j*(c+th*x/2)*Y))
        U=np.kron(U,u)
    return U

def dqd_build(N,edges,onsite,g,J):
    n=2*N; H=np.zeros((2**n,2**n),complex)
    for i,(eps,tc,EZ,dEZ,eta,chi) in enumerate(onsite):
        t,s=2*i,2*i+1
        H+=(-eps/2*op(n,{t:Z})-tc*op(n,{t:X})+EZ/2*op(n,{s:Z})
            +eta*op(n,{t:Y,s:Y})+chi*op(n,{t:Z,s:X})+dEZ/2*op(n,{t:Z,s:Z}))
    for (i,j),gij,Jij in zip(edges,g,J):
        H+=gij*op(n,{2*i:Z,2*j:Z})-Jij*op(n,{2*i+1:X,2*j+1:X})
    return H

def dqd_unconditional(seed=1):
    """Proposition 8 on random single double dots (degenerate fields, mixed signs) and on
    coupled triangles; two-locality of the rotated Hamiltonian; Proposition 9's exact
    maximal positive element on random triangles with J>0."""
    rng=np.random.default_rng(seed)
    def worst(H):
        o=H[~np.eye(len(H),dtype=bool)]
        return float(max(np.max(o.real),np.max(np.abs(o.imag)),0.))
    single=0.; kinds=dict(generic=0,h_equals_delta_half_chi_zero=0,no_spin_field=0,chi_zero=0)
    outside=0
    for k in range(1000):
        tc=rng.uniform(0.1,40); eta=rng.uniform(-60,60); eps=rng.uniform(-30,30)
        EZ,dEZ,chi=rng.uniform(-60,60,3); r=k%5
        if r==1: EZ=dEZ; chi=0.; kinds['h_equals_delta_half_chi_zero']+=1
        elif r==2: EZ=dEZ=chi=0.; kinds['no_spin_field']+=1
        elif r==3: chi=0.; kinds['chi_zero']+=1
        else: kinds['generic']+=1
        th=math.atan2(eta,tc); h,d=EZ/2,dEZ/2
        if not ((h+d)*math.cos(2*th)>=chi*math.sin(2*th) and h-d>=0 and abs(eta)<=tc): outside+=1
        H=dqd_build(1,[],[(eps,tc,EZ,dEZ,eta,chi)],[],[])
        U=dqd_offset_unitary(1,[(tc,EZ,dEZ,eta,chi)]); single=max(single,worst(U@H@U.conj().T))
    assert single<1e-12
    tri=[(0,1),(1,2),(0,2)]; coupled=0.
    for k in range(20):
        onsite=[(rng.uniform(-30,30),rng.uniform(0.1,40),*rng.uniform(-60,60,2),
                 rng.uniform(-60,60),rng.uniform(-20,20)) for _ in range(3)]
        H=dqd_build(3,tri,onsite,rng.uniform(-40,40,3),[0.]*3)
        U=dqd_offset_unitary(3,[o[1:] for o in onsite]); coupled=max(coupled,worst(U@H@U.conj().T))
    assert coupled<1e-12
    # two-locality: Pauli expansion of the rotated triangle
    onsite=[(3.,20.,24.,4.,10.,2.),(-5.,15.,-30.,10.,-8.,1.),(0.,25.,0.,0.,12.,0.)]
    H=dqd_build(3,tri,onsite,[-25.,10.,-40.],[0.]*3)
    U=dqd_offset_unitary(3,[o[1:] for o in onsite]); Hp=U@H@U.conj().T
    paulis=dict(I=I,X=X,Y=Y,Z=Z); offdiag_terms={}; maxweight=0
    for lab in itertools.product('IXYZ',repeat=6):
        M=np.ones((1,1))
        for a in lab: M=np.kron(M,paulis[a])
        cf=np.trace(M.conj().T@Hp)/64
        if abs(cf)>1e-10:
            assert abs(cf.imag)<1e-12
            maxweight=max(maxweight,sum(a!='I' for a in lab))
            if any(a in 'XY' for a in lab): offdiag_terms[''.join(lab)]=float(cf.real)
    assert maxweight<=2
    for i,(eps,tc,EZ,dEZ,eta,chi) in enumerate(onsite):   # -rho tau^x and -a P^+ sigma^x, a>=0
        lab=lambda d: ''.join(d.get(k,'I') for k in range(6))
        assert abs(offdiag_terms.get(lab({2*i:'X'}),0.)+math.hypot(tc,eta))<1e-10
        sx=offdiag_terms.get(lab({2*i+1:'X'}),0.); zx=offdiag_terms.get(lab({2*i:'Z',2*i+1:'X'}),0.)
        assert abs(sx-zx)<1e-10 and sx<=1e-12
    assert len(offdiag_terms)<=9
    # Proposition 9: predicted largest positive element on random triangles with J>=0
    mism=0; dev=0.; inside=0
    for k in range(500):
        sg=rng.choice([-1.,1.]); tcs=rng.uniform(1,40,3); etas=sg*tcs*rng.uniform(0,1,3)
        if k%2:     # generic fields
            onsite=[(rng.uniform(-30,30),tcs[i],rng.uniform(-60,60),rng.uniform(-40,40),etas[i],
                     rng.uniform(-10,10)) for i in range(3)]; Js=rng.uniform(0,6,3)
        else:       # fields near the certified region
            onsite=[(rng.uniform(-30,30),tcs[i],rng.uniform(20,80),rng.uniform(-10,10),etas[i],
                     rng.uniform(-3,3)) for i in range(3)]; Js=rng.uniform(0,2,3)
        H=dqd_build(3,tri,onsite,rng.uniform(-40,40,3),Js)
        U=np.ones((1,1)); pred=0.
        for i,(eps,tc,EZ,dEZ,eta,chi) in enumerate(onsite):
            th=math.atan2(eta,tc); h,d=EZ/2,dEZ/2; u=np.zeros((4,4),complex)
            for x,P in ((1,np.diag([1.,0.])),(-1,np.diag([0.,1.]))):
                u+=np.kron(P,expm(-1j*((th-math.pi/2)/2+th*x/2)*Y))
            U=np.kron(U,u); sJ=sum(Js[e] for e,(a,b) in enumerate(tri) if i in (a,b))
            pred=max(pred,-(h-d),-(h+d)*math.cos(2*th)+chi*math.sin(2*th)+abs(math.sin(2*th))*sJ)
        w=worst(U@H@U.conj().T); pred=float(pred); dev=max(dev,abs(w-pred)); inside+=int(pred<=0)
        mism+=int((w<1e-12)!=(pred<=1e-12))
    assert mism==0 and dev<1e-12
    return dict(single_dots=1000,kinds=kinds,outside_eq63_or_hypotheses=outside,
                single_max_forbidden=single,coupled_triangles=20,coupled_max_forbidden=coupled,
                rotated_max_pauli_weight=maxweight,rotated_offdiagonal_terms=offdiag_terms,
                prop9_random_triangles=500,prop9_certified=inside,prop9_mismatches=mism,
                prop9_max_deviation=dev)

def dqd_array(restarts=10):
    """Ge heavy-hole flopping-mode qubits (Mutter-Burkard Eq. 12) coupled capacitively
    (g tau^z tau^z) and through a resonator (-J sigma^x sigma^x); three DQDs on a triangle.
    Qubit order per DQD: (tau, sigma).  Energies in micro-eV."""
    from scipy.special import logsumexp
    N=3; n=2*N; E=[(0,1),(1,2),(0,2)]
    def build(eps,tc,EZ,dEZ,eta,chi,g,J):
        H=np.zeros((2**n,2**n),complex)
        for i in range(N):
            t,s=2*i,2*i+1
            H+=(-eps/2*op(n,{t:Z})-tc*op(n,{t:X})+EZ/2*op(n,{s:Z})
                +eta*op(n,{t:Y,s:Y})+chi*op(n,{t:Z,s:X})+dEZ/2*op(n,{t:Z,s:Z}))
        for i,j in E:
            H+=g*op(n,{2*i:Z,2*j:Z})-J*op(n,{2*i+1:X,2*j+1:X})
        return H
    def certificate_unitary(tc,eta):
        th=math.atan2(eta,tc)
        u=np.zeros((4,4),complex)
        for x,P in ((1,np.diag([1.,0.])),(-1,np.diag([0.,1.]))):
            phi=(th-math.pi/2)/2+th*x/2
            u+=np.kron(P,expm(-1j*phi*Y))
        U=np.ones((1,1))
        for i in range(N): U=np.kron(U,u)
        return U
    def offdiag(H):
        return H[~np.eye(len(H),dtype=bool)]
    def avg_sign(H,b):
        Ha=H.copy(); m=~np.eye(len(H),dtype=bool); Ha[m]=-np.abs(Ha[m])
        e=np.linalg.eigvalsh(H); ea=np.linalg.eigvalsh(Ha)
        return float(np.exp(logsumexp(-b*e)-logsumexp(-b*ea)))
    # single-DQD rotation identities used in the proof
    for phi in (0.3,-1.1):
        R=expm(-1j*phi*Y)
        assert np.allclose(R@Z@R.conj().T,math.cos(2*phi)*Z+math.sin(2*phi)*X)
        assert np.allclose(R@X@R.conj().T,math.cos(2*phi)*X-math.sin(2*phi)*Z)
    tc,eta=20.,10.; th=math.atan2(eta,tc); rho=math.hypot(tc,eta)
    # tunneling block becomes -rho tau^x exactly
    uu=np.zeros((4,4),complex)
    for x,P in ((1,np.diag([1.,0.])),(-1,np.diag([0.,1.]))):
        uu+=np.kron(P,expm(-1j*((th-math.pi/2)/2+th*x/2)*Y))
    T=-tc*np.kron(X,I)+eta*np.kron(Y,Y)
    assert np.allclose(uu@T@uu.conj().T,-rho*np.kron(X,I))
    cases=(('P1',dict(eps=0.,tc=20.,EZ=24.,dEZ=0.,eta=10.,chi=0.,g=-25.,J=1.)),
           ('P2',dict(eps=0.,tc=20.,EZ=24.,dEZ=0.,eta=10.,chi=0.,g=-25.,J=4.4)),
           ('P3',dict(eps=0.,tc=20.,EZ=24.,dEZ=0.,eta=10.,chi=0.,g=-25.,J=4.6)),
           ('P4',dict(eps=8.,tc=20.,EZ=24.,dEZ=4.,eta=10.,chi=2.,g=-25.,J=3.)),
           ('P5',dict(eps=0.,tc=20.,EZ=58.,dEZ=0.,eta=10.,chi=0.3,g=-25.,J=1.)),
           ('P6',dict(eps=0.,tc=10.,EZ=24.,dEZ=0.,eta=10.,chi=0.,g=-25.,J=3.)),
           ('P7',dict(eps=0.,tc=43.,EZ=58.,dEZ=0.,eta=0.7,chi=0.05,g=-25.,J=0.)),
           ('P8',dict(eps=0.,tc=20.,EZ=24.,dEZ=0.,eta=10.,chi=0.,g=-25.,J=0.)),   # row A with J=0
           ('P9',dict(eps=0.,tc=10.,EZ=24.,dEZ=0.,eta=20.,chi=0.,g=-25.,J=0.)))   # eta=2t, outside Eq. (63)
    rows=[]
    for name,p in cases:
        H=build(**p)
        th=math.atan2(p['eta'],p['tc']); h=p['EZ']/2; d=p['dEZ']/2
        lhs=(h+d)*math.cos(2*th); rhs=p['chi']*math.sin(2*th)+abs(math.sin(2*th))*2*p['J']
        holds=(lhs>=rhs) and (h-d>=0)                      # Eq. (63), exact form
        U=certificate_unitary(p['tc'],p['eta']); o=offdiag(U@H@U.conj().T)
        worst=float(max(np.max(o.real),np.max(np.abs(o.imag))))
        assert (worst<1e-12)==holds
        extra={}
        if p['J']==0.:                                     # Proposition 8 offset cures every J=0 row
            U8=dqd_offset_unitary(N,[(p['tc'],p['EZ'],p['dEZ'],p['eta'],p['chi'])]*N)
            o8=offdiag(U8@H@U8.conj().T)
            extra['max_positive_offdiagonal_after_prop8']=float(max(np.max(o8.real),np.max(np.abs(o8.imag))))
            assert extra['max_positive_offdiagonal_after_prop8']<1e-12
        rows.append(dict(case=name,**p,lhs=lhs,rhs=rhs,certificate=holds,
                         max_positive_offdiagonal_after=worst,**extra,
                         natural_sign={str(b):avg_sign(H,b) for b in (0.25,1.,4.)}))
    # the natural-basis loop tau^x, tau^y sigma^y, tau^x, tau^y sigma^y has amplitude -tc^2 eta^2
    A=-20.*np.kron(X,I); B=10.*np.kron(Y,Y); M=A@B@A@B
    assert np.allclose(np.diag(M),-(20.*10.)**2)
    # product-unitary search: no product of single-qubit unitaries is found that cures P1
    def su2p(q):
        a,b,c=q
        return (np.array([[math.cos(a/2),-math.sin(a/2)],[math.sin(a/2),math.cos(a/2)]])
                @np.diag([np.exp(-1j*b/2),np.exp(1j*b/2)])
                @np.array([[math.cos(c/2),-math.sin(c/2)],[math.sin(c/2),math.cos(c/2)]]))
    def obj(q,H):
        V=np.ones((1,1))
        for k in range(n): V=np.kron(V,su2p(q[3*k:3*k+3]))
        o=offdiag(V@H@V.conj().T)
        return float(np.sum(np.maximum(0,o.real)**2)+np.sum(o.imag**2))
    product=[]
    for name in ('P1','P4'):
        H=build(**dict(cases)[name])
        rg=np.random.default_rng(0); vals=[]
        for _ in range(restarts):
            res=minimize(obj,rg.uniform(0,2*np.pi,3*n),args=(H,),method='Powell',
                         options=dict(maxiter=4000,ftol=1e-13,xtol=1e-10))
            vals.append(res.fun)
        assert min(vals)>1.
        product.append(dict(case=name,restarts=restarts,minimum=float(min(vals)),
                            median=float(np.median(vals)),
                            original_basis=obj(np.zeros(3*n),H)))
    # micromagnet (Si) flopping-mode qubits: a fixed pi/2 rotation of every spin about y cures them
    Bz,bz,bx,tcs=24.,2.,2.,10.
    Hs=np.zeros((2**n,2**n),complex)
    for i in range(N):
        t,s=2*i,2*i+1
        Hs+=tcs*op(n,{t:X})+0.5*(Bz*op(n,{s:Z})+bz*op(n,{s:Z,t:Z})+bx*op(n,{s:X,t:Z}))
    for i,j in E: Hs+=-25.*op(n,{2*i:Z,2*j:Z})
    V=np.ones((1,1)); R=expm(-1j*(math.pi/4)*Y)
    for i in range(N): V=np.kron(np.kron(V,Z),Z@R)        # Z on each spin and tau fixes the signs
    o=offdiag(V@Hs@V.conj().T)
    si_worst=float(max(np.max(o.real),np.max(np.abs(o.imag))))
    assert si_worst<1e-12
    assert avg_sign(Hs,4.)<0.999                          # it had a sign problem to begin with
    # size dependence on open chains of N=1..5 double dots, J=0
    def chain(Nc,eps,tc,EZ,eta,chi,g):
        m=2*Nc; Hc=np.zeros((2**m,2**m),complex)
        for i in range(Nc):
            t,s=2*i,2*i+1
            Hc+=(-eps/2*op(m,{t:Z})-tc*op(m,{t:X})+EZ/2*op(m,{s:Z})
                 +eta*op(m,{t:Y,s:Y})+chi*op(m,{t:Z,s:X}))
        for i in range(Nc-1): Hc+=g*op(m,{2*i:Z,2*i+2:Z})
        return Hc
    scaling=[]
    for label,pc in (('strong',dict(eps=0.,tc=20.,EZ=24.,eta=10.,chi=0.,g=-25.)),
                     ('weak',dict(eps=0.,tc=43.,EZ=58.,eta=0.7,chi=0.05,g=-25.))):
        logs=[-math.log(avg_sign(chain(Nc,**pc),4.)) for Nc in range(1,6)]
        inc=[logs[k+1]-logs[k] for k in range(4)]
        assert all(v>0 for v in inc)                       # the sign decreases with every added double dot
        scaling.append(dict(case=label,**pc,beta=4.,minus_log_sign=logs,increments=inc))
    return dict(cases=rows,product_search=product,size_scaling=scaling,
                micromagnet=dict(natural_sign_beta4=avg_sign(Hs,4.),
                                 max_positive_offdiagonal_after_fixed_rotation=si_worst))


# ---------------------------------------------------------------- v4 additions
# Three-spin models with visible spins 1,3 and hidden spin 2.  Visible configurations
# are Z eigenvalue pairs (z1,z3); 'V' flips spin 1 and 'C' flips spin 3.

def h3(terms):
    """Sum of (coefficient, {qubit:Pauli}) on three qubits (0,1,2 = spins 1,2,3)."""
    return sum(c*op(3,t) for c,t in terms)

def example_a():
    return h3([(1,{0:Z}),(1,{1:Z}),(1,{2:Z}),(-2,{1:Z,2:Z}),(2,{0:X}),
               (0.5,{0:Y,1:Y}),(1,{2:X})]).real

def separation_model(h,J1,J3,h1,h3_,K,lam=1.,mu=1.):
    """H = (h + J1 Z1 + J3 Z3) Z2 + h1 Z1 + h3 Z3 - K Z1 Z3 + lam (X1 + Y1 Y2) + mu X3."""
    return h3([(h,{1:Z}),(J1,{0:Z,1:Z}),(J3,{2:Z,1:Z}),(h1,{0:Z}),(h3_,{2:Z}),
               (-K,{0:Z,2:Z}),(lam,{0:X}),(lam,{0:Y,1:Y}),(mu,{2:X})]).real

def _vis_index(z1,z3):
    b0=0 if z1==1 else 1; b2=0 if z3==1 else 1
    return [4*b0+0+b2,4*b0+2+b2]            # hidden spin 2 up, down

def visible_path(start,word):
    p=[tuple(start)]
    for w in word:
        z1,z3=p[-1]; p.append((-z1,z3) if w=='V' else (z1,-z3))
    return p

def skeleton_generator(H,path):
    """Block-bidiagonal generator of a visible-skeleton group: diagonal blocks are H
    restricted to each visible configuration (hidden dynamics included), subdiagonal
    blocks are the visible transition blocks of H."""
    q=len(path)-1; B=np.zeros((2*(q+1),2*(q+1)),dtype=H.dtype)
    for j,c in enumerate(path):
        ic=_vis_index(*c); B[2*j:2*j+2,2*j:2*j+2]=H[np.ix_(ic,ic)]
        if j: B[2*j:2*j+2,2*j-2:2*j]=H[np.ix_(ic,_vis_index(*path[j-1]))]
    return B

def skeleton_corner(H,start,word,beta):
    path=visible_path(start,word); B=skeleton_generator(H,path)
    return expm(-beta*B)[-2:,:2]

def skeleton_weight(H,start,word,beta):
    return float(np.trace(skeleton_corner(H,start,word,beta)).real)

def closed_words(q):
    for w in itertools.product('VC',repeat=q):
        if w.count('V')%2==0 and w.count('C')%2==0: yield ''.join(w)

def expm_decimal_corner(B,beta,prec=50,squarings=10,terms=40):
    """[exp(-beta B)] in Decimal arithmetic by scaling and squaring; returns the matrix."""
    with localcontext() as ctx:
        ctx.prec=prec
        n=B.shape[0]; s=Decimal(2)**squarings
        A=[[Decimal(repr(float(-beta*B[i,j])))/s for j in range(n)] for i in range(n)]
        def mm(P,Q):
            return [[sum(P[i][k]*Q[k][j] for k in range(n) if P[i][k] and Q[k][j])
                     for j in range(n)] for i in range(n)]
        E=[[Decimal(int(i==j)) for j in range(n)] for i in range(n)]
        T=[row[:] for row in E]
        for k in range(1,terms+1):
            T=mm(T,A); T=[[x/Decimal(k) for x in row] for row in T]
            E=[[E[i][j]+T[i][j] for j in range(n)] for i in range(n)]
        for _ in range(squarings): E=mm(E,E)
        return E

def single_qubit_cliffords():
    Hd=np.array([[1,1],[1,-1]],complex)/math.sqrt(2); S=np.diag([1,1j])
    def key(U):
        f=U.flatten(); k=int(np.argmax(np.abs(f)>1e-9)); ph=f[k]/abs(f[k])
        return tuple(np.round(f/ph,6))
    cl=[np.eye(2,dtype=complex)]; seen={key(cl[0])}; frontier=list(cl)
    while frontier:
        new=[]
        for U in frontier:
            for g in (Hd,S):
                V=g@U; k=key(V)
                if k not in seen: seen.add(k); cl.append(V); new.append(V)
        frontier=new
    assert len(cl)==24
    return cl

def sign_gauge_exists(Hp,tol=1e-10):
    """True if a diagonal phase gauge makes every off-diagonal element real and <=0."""
    n=Hp.shape[0]; ph=[None]*n
    for s0 in range(n):
        if ph[s0] is not None: continue
        ph[s0]=1.+0j; stack=[s0]
        while stack:
            i=stack.pop()
            for j in range(n):
                if i==j or abs(Hp[i,j])<tol: continue
                want=-abs(Hp[i,j])*ph[i]/Hp[i,j]
                if ph[j] is None: ph[j]=want; stack.append(j)
                elif abs(ph[j]-want)>1e-8: return False
    return True

def clifford_cures(H):
    cl=single_qubit_cliffords(); found=[]
    for a,b,c in itertools.product(range(24),repeat=3):
        U=np.kron(np.kron(cl[a],cl[b]),cl[c])
        if sign_gauge_exists(U@H@U.conj().T): found.append((a,b,c))
    return found,cl

def product_search(H,restarts,seed):
    rng=np.random.default_rng(seed)
    Hc=H.astype(complex); scale=np.abs(Hc-np.diag(np.diag(Hc))).sum()
    def su2(p): return expm(-1j*(p[0]*X+p[1]*Y+p[2]*Z))
    def f(p):
        U=np.kron(np.kron(su2(p[0:3]),su2(p[3:6])),su2(p[6:9]))
        o=U@Hc@U.conj().T; o=o-np.diag(np.diag(o))
        return float((np.abs(o)+o.real).sum()/2/scale)
    vals=[]
    for _ in range(restarts):
        r=minimize(f,rng.uniform(0,2*math.pi,9),method='Powell',
                   options=dict(maxiter=4000,xtol=1e-10,ftol=1e-13))
        vals.append(r.fun)
    return sorted(vals)

def gauge_invariance(beta=4.):
    """Tr G is invariant under any visible-controlled similarity; diagonal entries are not."""
    rng=np.random.default_rng(7); H=example_a()
    confs=[(1,1),(1,-1),(-1,1),(-1,-1)]
    Sx={c:rng.normal(size=(2,2))+2*np.eye(2) for c in confs}
    S=np.zeros((8,8))
    for c in confs:
        ic=_vis_index(*c); S[np.ix_(ic,ic)]=Sx[c]
    Hp=S@H@np.linalg.inv(S)
    worst=0.; moved=0.
    for word,start in (('CVVCVVCC',(-1,1)),('VVVVCVCV',(1,-1)),('VCVCVVVVVVVVVVVV',(-1,1))):
        G=skeleton_corner(H,start,word,beta); Gp=skeleton_corner(Hp,start,word,beta)
        worst=max(worst,abs(np.trace(G)-np.trace(Gp))/abs(np.trace(G)))
        moved=max(moved,float(np.max(np.abs(np.diag(G)-np.diag(Gp))/np.abs(np.trace(G)))))
    assert worst<1e-10 and moved>1e-3
    return dict(max_relative_trace_change=worst,max_relative_endpoint_change=moved)

def example_a_all_orders():
    """Example A fails the certificate, and its hidden-traced groups turn negative at order 16."""
    H=example_a()
    # certificate of Corollary 1: |h_h|+|J_1h| >= |J_3h| with h_h=1, J_1h=0, J_3h=-2
    assert abs(1)+abs(0)<abs(-2)
    word,start='VCVCVVVVVVVVVVVV',(-1,1)
    curve={b:skeleton_weight(H,start,word,b) for b in (3.,4.,5.,6.,6.5,7.)}
    assert all(curve[b]>0 for b in (3.,4.,5.,6.)) and curve[6.5]<0 and curve[7.]<0
    B=skeleton_generator(H,visible_path(start,word))
    E=expm_decimal_corner(B,7.)
    n=B.shape[0]; ref=E[n-2][0]+E[n-1][1]
    assert abs(float(ref)-curve[7.])/abs(curve[7.])<1e-9 and ref<0
    Z7=float(np.trace(expm(-7.*H)))
    # exhaustive: every closed visible sequence of order <=12 at three temperatures,
    # and of order 14 at beta=7, from all four visible starts, is positive
    starts=[(1,1),(1,-1),(-1,1),(-1,-1)]; count=0; smallest=np.inf
    for q in range(2,15,2):
        betas=(5.,7.,10.) if q<=12 else (7.,)
        for w in closed_words(q):
            for s in starts:
                for b in betas:
                    v=skeleton_weight(H,s,w,b); count+=1; smallest=min(smallest,v)
    assert smallest>0
    return dict(word=word,start=start,weights=curve,decimal_beta7=str(+ref),
                partition_function_beta7=Z7,exhaustive_groups=count,
                exhaustive_smallest=smallest)

def pair_kernel(A,Bm,T,weight=None):
    """int_0^T phi(t) e^{-(T-t)A} e^{-tB} dt with phi=1 or phi=T-t."""
    Zr=np.zeros((2,2)); I2=np.eye(2)
    if weight is None:
        return expm(T*np.block([[-A,I2],[Zr,-Bm]]))[:2,2:]
    return expm(T*np.block([[-A,I2,Zr],[Zr,-A,I2],[Zr,Zr,-Bm]]))[:2,4:]

def separation(pars=(0.2,1.35,1.65,0.5,0.3,1.0)):
    h,J1,J3,h1,h3_,K=pars
    H=separation_model(*pars)
    g=lambda z1,z3: h+J1*z1+J3*z3
    d=lambda z1,z3: h1*z1+h3_*z3-K*z1*z3
    # hypotheses (a)-(c)
    assert abs(h)+abs(J1)<abs(J3)
    # hypothesis of the product-unitary obstruction (lambda = 1): h h1 J1 > 0, J3 K != 0,
    # and |h/J1| < |h1|/sqrt(lambda^2+h1^2)
    assert h*h1*J1>0 and J3*K!=0
    product_bounds=(abs(h/J1),abs(h1)/math.hypot(1.,h1)); assert product_bounds[0]<product_bounds[1]
    margins=[]
    for s in ((1,1),(-1,-1)):
        for w,kind in (((-s[0],s[1]),'spin1'),((s[0],-s[1]),'spin3')):
            need=1+math.sqrt(2) if kind=='spin1' else 1.
            ratio=abs(g(*s))/abs(g(*w)); E=d(*w)-d(*s)
            assert ratio>=need and E>=0
            margins.append(dict(strong=s,weak=w,edge=kind,field_ratio=ratio,energy_offset=E))
    # the gauge of Theorem 3 at c=0: blocks d + g P_{x1}, transitions scalar
    Mm=(Z+X)/math.sqrt(2); Nm=(Z-X)/math.sqrt(2)
    blocks={c:d(*c)*np.eye(2)+g(*c)*(Nm if c[0]==1 else Mm) for c in ((1,1),(1,-1),(-1,1),(-1,-1))}
    # pair kernels of the lemma, in the frame where strong blocks are good: check entrywise
    worst=np.inf
    Ts=np.concatenate([np.geomspace(1e-3,1,40),np.linspace(1.,40.,200)])
    rot_frames=[]
    for k in range(16):                       # find the frame: rotation by k*pi/8
        R=rot(k*math.pi/8)
        Db={c:R@blocks[c]@R.T for c in blocks}
        if all(Db[s][0,1]<=1e-12 for s in ((1,1),(-1,-1))): rot_frames.append((k,Db))
    k,Db=rot_frames[0]
    for s in ((1,1),(-1,-1)):
        for w in ((-s[0],s[1]),(s[0],-s[1])):
            for wt in (None,'A'):
                for T in Ts:
                    Kt=pair_kernel(Db[s],Db[w],T,wt); worst=min(worst,Kt.min()/np.abs(Kt).max())
    assert worst>-1e-12
    # the integrand is not pointwise positive: VVCVCV from (+1,+1) at durations (6,2,0,4,7,0)
    pw_path=visible_path((1,1),'VVCVCV')[:-1]; Pm=np.eye(2)
    for tau,c in zip((6.,2.,0.,4.,7.,0.),pw_path):
        x=tau*g(*c); A=Nm if c[0]==1 else Mm
        Pm=(math.cosh(x)*np.eye(2)-math.sinh(x)*A)@Pm
    pointwise=float(np.trace(Pm)/np.linalg.norm(Pm))
    integrated=skeleton_weight(H,(1,1),'VVCVCV',19.)   # durations above sum to 19
    assert pointwise<-0.7 and integrated>0
    # random closed visible sequences: strong-rooted, weak-rooted, and root-paired weights
    rng=np.random.default_rng(11); counts=dict(strong=0,weak=0,paired=0); n=0; low=np.inf
    for qrange,N,betas in (((2,18),800,(2.,5.,10.,20.,40.)),((18,41),200,(10.,30.,60.))):
        for _ in range(N):
            q=2*int(rng.integers(*qrange)); pV=rng.uniform(0.15,0.9)
            w=''.join(np.where(rng.random(q)<pV,'V','C'))
            if w.count('V')%2: w=w[:-1]+('C' if w[-1]=='V' else 'V')
            if w.count('C')%2: continue
            b=float(rng.choice(betas)); s=[(1,1),(-1,-1)][int(rng.integers(2))]
            p=visible_path(s,w)
            ws=skeleton_weight(H,s,w,b); ww=skeleton_weight(H,p[1],w[1:]+w[:1],b)
            n+=1; counts['strong']+=ws<0; counts['weak']+=ww<0; counts['paired']+=(ws+ww)<0
            low=min(low,ws/abs(ws+ww+1e-300))
    assert counts['strong']==0 and counts['paired']==0
    # no Clifford product, and no product found by search, cures the working point
    cures,cl=clifford_cures(H)
    assert len(cures)==0
    search=product_search(H,10,3)
    # zero-field model: the theorem applies but a Hadamard on spin 1 cures it outright
    H0=separation_model(0.,1.35,1.65,0.,0.,0.)
    cures0,_=clifford_cures(H0)
    Hd=np.array([[1,1],[1,-1]])/math.sqrt(2)
    U=np.kron(np.kron(Hd,I),I); assert sign_gauge_exists(U@H0@U.T)
    # Example A is cured by single-spin Cliffords as well
    curesA,_=clifford_cures(example_a().astype(complex))
    assert len(cures0)>0 and len(curesA)>0
    # weak-rooted groups can be negative when the weak fields are not small enough
    Hw=separation_model(0.,0.1,1.,0.,0.,0.)
    wv,sv,bw='VCVVVCVCVCVV',(1,1),20.
    p=visible_path(sv,wv)
    pair=dict(strong_rooted=skeleton_weight(Hw,sv,wv,bw),
              weak_rooted=skeleton_weight(Hw,p[1],wv[1:]+wv[:1],bw))
    assert pair['strong_rooted']>0 and pair['weak_rooted']<0 and sum(pair.values())>0
    return dict(parameters=dict(h=h,J1=J1,J3=J3,h1=h1,h3=h3_,K=K),edges=margins,
                product_obstruction_bounds_v1=product_bounds,
                frame_rotation_in_units_of_pi_over_8=k,pair_kernel_min_normalized_entry=worst,
                pointwise_trace_over_norm=pointwise,integrated_weight_beta19=integrated,
                random_groups=n,negatives=counts,clifford_cures=len(cures),
                product_search_relative_nu=search[:3],product_search_median=float(np.median(search)),
                zero_field_clifford_cures=len(cures0),example_a_clifford_cures=len(curesA),
                weak_rooted_example=dict(J1_over_J3=0.1,word=wv[1:]+wv[:1],start=p[1],beta=bw,**pair))

def dqd_product_nogo():
    """|eta| > sqrt(chi^2+delta^2/4) excludes every product cure; check the rows of Table I."""
    cases=dict(A=(20,10,0,0),B=(20,10,0,0),C=(20,10,0,0),D=(20,10,2,4),E=(20,10,0.3,0),
               F=(10,10,0,0),G=(43,0.7,0.05,0),Aprime=(20,10,0,0),H=(10,20,0,0))
    out={}
    for k,(t,eta,chi,delta) in cases.items():
        bound=math.sqrt(chi**2+delta**2/4); assert t!=0 and abs(eta)>bound
        out[k]=dict(eta=eta,bound=bound)
    return out

def lattice_checks():
    """Floating-point cross-checks for the lattice theorem: open-chain average signs at
    kappa=0.02, beta=4 (lambda=3), and the cyclic-root normalization for VV and VVVV."""
    from scipy.special import logsumexp
    from scipy.integrate import quad, tplquad
    def unit(n, o, lam=3.):
        a, b, c = o, o + 1, o + 2
        return (0.2*op(n,{b:Z})+1.35*op(n,{a:Z,b:Z})+1.65*op(n,{c:Z,b:Z})+0.5*op(n,{a:Z})
                +0.3*op(n,{c:Z})-1.0*op(n,{a:Z,c:Z})+lam*op(n,{a:X})+lam*op(n,{a:Y,b:Y})
                +1.0*op(n,{c:X}))
    def chain_sign(nu, kap, beta=4.):
        n = 3*nu; H = sum(unit(n, 3*u) for u in range(nu))
        for u in range(nu - 1):
            H = H - kap*op(n, {3*u:Z, 3*u+2:Z, 3*u+3:Z, 3*u+5:Z})
        H = np.real(H); A = H.copy(); m = ~np.eye(len(H), dtype=bool); A[m] = -np.abs(A[m])
        return float(np.exp(logsumexp(-beta*np.linalg.eigvalsh(H))
                            - logsumexp(-beta*np.linalg.eigvalsh(A))))
    r4 = chain_sign(1, 0.)
    assert abs(r4 - 0.0604484768905) < 1e-12
    signs = {nu: chain_sign(nu, 0.02) for nu in (2, 3)}
    for nu, sg in signs.items():
        assert sg < (math.exp(0.16)*r4)**nu
    b, Es, Ew = 1.3, 0.2, 1.1
    def K(E):
        q = len(E) - 1; B = np.diag(E) + np.diag(np.ones(q), -1)
        return (-1)**q*expm(-b*B)[q, 0]
    vv_rooted = K([Es, Ew, Es]) + K([Ew, Es, Ew])
    vv_mark = b*quad(lambda t: math.exp(-Es*(b - t) - Ew*t), 0, b, epsabs=1e-14)[0]
    v4_rooted = K([Es, Ew, Es, Ew, Es]) + K([Ew, Es, Ew, Es, Ew])
    inner = tplquad(lambda t2, t1, T1: math.exp(-Es*(b - t1 - t2) - Ew*(t1 + t2)),
                    0, b, lambda T1: 0, lambda T1: T1, lambda T1, t1: 0,
                    lambda T1, t1: b - T1, epsabs=1e-13)[0]
    v4_mark = b*inner/2                                   # p = 2 for the cycle (s,w,s,w)
    assert abs(vv_rooted - vv_mark) < 1e-11 and abs(v4_rooted - v4_mark) < 1e-11
    return dict(r4=r4, chain_signs_kappa002=signs,
                normalization=dict(VV=[vv_rooted, vv_mark], VVVV=[v4_rooted, v4_mark]))

def main():
    cpu='unknown'
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'): cpu=line.split(':',1)[1].strip(); break
    except OSError: pass
    print(json.dumps(dict(
        environment=dict(python=platform.python_version(),numpy=np.__version__,
            scipy=scipy.__version__,cpu=cpu,threads=1),
        basic=basic_checks(),group_weights=group_weight_identity(),
        shared_partner=shared_partner(),local_curability=local_curability(),
        spectra=spectra(),counterexamples=counterexamples(),
        vgp_cure=vgp_cure(),extensive_chain=extensive_chain(),
        cyclic_counterexample=cyclic_counterexample(),gauge=gauge_feasibility(),
        interacting_ring=interacting_ring(),marginal=marginal_identity(),
        hidden_exchange=hidden_exchange(),
        visible_exchange=visible_exchange(),
        bipartite_witness=bipartite_witness(),
        rung_comparison=rung_basis_comparison(),
        site_dependent=site_dependent_angles(),kagome=kagome_wedge(),
        eigenbasis_loops=eigenbasis_loops(),worked=worked_example(),
        bilayer=bilayer_grouping(),
        figures=figure_data(),
        cyclic=cyclic_identity(),positivity=sign_definite_positivity(),
        square=square_benchmarks(),chain=chain_thermodynamics(),
        two_qubit_orders=two_qubit_orders(),dqd_array=dqd_array(),
        dqd_unconditional=dqd_unconditional(),
        gauge_invariance=gauge_invariance(),example_a_all_orders=example_a_all_orders(),
        separation=separation(),dqd_product_nogo=dqd_product_nogo(),
        lattice=lattice_checks()),indent=2,default=str))

if __name__=='__main__': main()
