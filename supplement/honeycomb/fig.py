import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
fig,(a,b)=plt.subplots(1,2,figsize=(9.3,3.45),gridspec_kw={'width_ratios':[1.05,1.3]})
angles=np.arange(6)*np.pi/3
v=np.array([np.cos(angles),np.sin(angles)]).T
red='#a53525';blue='#184964';green='#08796e';tan='#c4781e'
for j,(c,k) in enumerate(zip([np.array([0,0]),3*v[0],3*v[1]],[0,2,4])):
    r=c+v
    a.add_patch(Polygon(r,closed=True,fc='#eaf1f4',ec=blue,lw=1.3))
    a.plot(*r.T,'o',c=blue,ms=4)
    a.text(*c,'Tile '+str(j),ha='center',va='center',size=8,color=blue)
    for l in [k-1,(k+2)%6]:
        a.plot(*np.stack([r[l],r[l]+v[l]]).T,ls='--',lw=1.5,color=tan)
        a.plot(*(r[l]+v[l]),'o',ms=4,color=tan)
    for u,w,color in [(r[(k+1)%6],r[k],green),(r[k],r[k]+v[k],red)]:
        a.annotate('',xy=w,xytext=u,arrowprops=dict(arrowstyle='->',lw=1.9,color=color,shrinkA=1,shrinkB=2))
    mid=r[k]+.5*v[k]
    a.text(*(mid+.41*(np.array([1.5,.866])-mid)),str(j),size=9,color=red,va='center',ha='center',weight='bold')
a.axis('equal');a.axis('off');a.set_title('a    Exchange across three tiles',loc='left',size=11,color=blue)
a.set_ylim(-2.2,4.9)
for V,color in enumerate([blue,green,red],1):
    d=np.loadtxt('run3%d.txt'%V)
    raw=[];grp=[];err=[]
    for n in (1,2,3):
        x=d[d[:,0]==n];w=x[:,2]*x[:,3];w/=w.sum()
        raw.append(w@(x[:,4]/x[:,3]))
        y=abs(x[:,8]);z=w@y
        grp.append(raw[-1]/z)
        err.append(grp[-1]*np.linalg.norm(w[::40]*y.reshape(-1,40).std(axis=1,ddof=1))*np.sqrt(40)/z)
    b.plot([1,2,3],raw,'o--',lw=1,ms=3,color=color)
    b.errorbar([1,2,3],grp,err,marker='s',lw=1.5,ms=3,color=color,label='$V/t=%d$'%V)
b.set_yscale('log');b.set_ylim(.012,1.28)
b.set_xticks([1,2,3]);b.set_xlabel(r'$\beta t$');b.set_ylabel('Average sign')
b.set_title('b    18 sites, 6 particles',loc='left',size=11,color=blue)
b.legend(frameon=False,fontsize=8,loc='lower left')
b.grid(axis='y',alpha=.2);b.spines[['right','top']].set_visible(False)
fig.tight_layout()
fig.savefig('exchange.pdf',bbox_inches='tight');fig.savefig('exchange.png',dpi=125,bbox_inches='tight')
