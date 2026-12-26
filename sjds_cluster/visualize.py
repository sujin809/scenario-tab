"""All data-set panels and all evaluation folds, displayed without fitting to synthetic rows."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

palette=['#306DB3','#E48D24','#00897D','#8051B5','#C54268']
colors=['#315DA5','#8138BA','#00827D']
slate,navy='#47617A','#0D2F51'
names={'adult':'Adult','default':'Credit','shoppers':'Shoppers'}
root,out=map(Path,sys.argv[1:3])
def setup(a):
    a.set(xticks=[],yticks=[],xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]))
    for spine in a.spines.values():spine.set_visible(False)
    a.set_facecolor('#F5F8FC')
def dots(a,p,c,s,alpha):
    a.scatter(*p.T,s=s,color=c,alpha=alpha,linewidths=0,rasterized=True)
def real_map(a):
    setup(a)
    for i,c in enumerate(palette):
        rows=real[y==i]
        dots(a,rows,c,3.2,.40)
    for i,c in enumerate(palette):
        sub=real[y==i]
        hist,xe,ye=np.histogram2d(*sub.T,bins=18,range=list(zip(lo,hi)))
        idx=np.argsort(-hist.ravel())
        for ix in idx:
            j,k=np.unravel_index(ix,hist.shape)
            point=np.array([(xe[j]+xe[j+1])/2,(ye[k]+ye[k+1])/2])
            if all(np.linalg.norm((point-other)/(hi-lo))>.095 for other in placed):break
        a.text(*point,'C'+str(i+1),ha='center',va='center',size=10,weight='bold',color='white',
               bbox=dict(boxstyle='round,pad=.28',fc=c,ec='white',lw=1))
        placed.append(point)
def scene(a,g,kind):
    setup(a)
    hit=y==g-1
    dots(a,real[~hit],'#ACBECD',.9,.17)
    dots(a,real[hit],'#EB8A19',1.6,.44)
    if kind:
        p=gen[(fold==g)&(tag==kind)]
        if len(p):dots(a,p,colors[kind-1],3.5,.57)
        else:a.text(.5,.5,'Not generated\nAge ceiling reached',transform=a.transAxes,ha='center',va='center',color=slate,weight='bold',
                    bbox=dict(boxstyle='round,pad=.6',fc='#FFFFFF',ec='#E3EAF1'))
def header(title,sub):
    fig.text(.041,.955,title,color=navy,weight='bold',fontsize=21)
    fig.text(.041,.921,sub,color=slate,fontsize=11)
def bottom(msg):
    fig.text(.041,.029,msg,color=slate,fontsize=10)
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
with PdfPages(out/'SJDS_LOCO_Maps.pdf') as pdf:
    for name,title in names.items():
        f=root/name
        y=np.load(f/'group.npy')
        obj=np.load(f/'map.npz')
        real,gen,tag,fold=[obj[k] for k in ['real','generated','kind','fold']]
        assert len(y)==len(real) and len(gen)==(12000 if name=='adult' else 18000)
        joined=np.vstack([real,gen])
        pad=np.ptp(joined,axis=0)*.06
        lo,hi=joined.min(0)-pad,joined.max(0)+pad
        fig,a=plt.subplots(figsize=(6.8,5.2))
        fig.subplots_adjust(0,0,1,1)
        placed=[]
        real_map(a)
        fig.savefig(f/'real.png',dpi=190)
        plt.close(fig)
        geo=pd.read_csv(f/'geometry.csv')
        fig=plt.figure(figsize=(13.6,10))
        header(title+'   /   Real clusters and the C5 holdout',f'{len(y):,} real records     •     No target in UMAP     •     Real data fitted once, synthetic rows transformed into the same coordinates')
        placed=[]
        real_map(fig.add_axes([.041,.484,.443,.362]))
        scene(fig.add_axes([.516,.484,.443,.362]),5,0)
        fig.text(.041,.862,'Benchmark clusters',color=navy,weight='bold',size=14)
        fig.text(.516,.862,'C1–C4 training     /     C5 withheld',color=navy,weight='bold',size=14)
        fig.text(.041,.444,'C5 in orange below     /     Each synthetic arm overlays the same frozen partition',color=slate,size=12)
        for j in range(3):
            x=.041+.31*j
            fig.text(x,.395,['T1    Observed','T2    New combination','T3    Upper range'][j],color=colors[j],weight='bold',size=13)
            scene(fig.add_axes([x,.125,.298,.254]),5,j+1)
            vals=geo[(geo.group==5)&(geo.kind==j+1)]
            if len(vals):
                r=vals.iloc[0]
                fig.text(x,.091,f'C5 hit {r.hit:.1%}    /    C5 coverage {r.coverage:.1%}',color=slate,size=11)
        bottom('Hit and 5-neighbour coverage use the original context features. Rank encoding saturates outside the training range. Overlap does not imply recovery.')
        fig.savefig(f/'example.png',dpi=150)
        pdf.savefig(fig,dpi=160)
        plt.close(fig)
        fig=plt.figure(figsize=(13.6,14))
        header(title+'   /   All five holdouts','One row per withheld cluster (orange). Gray points show real training records. Each generated set contains 1,200 rows.')
        for j,text in enumerate(['Real split','T1   Observed','T2   Combination','T3   Upper range']):
            fig.text(.062+.232*j,.878,text,color=([navy]+colors)[j],weight='bold',size=13)
        for g in range(1,6):
            by=.706-(g-1)*.16
            fig.text(.022,by+.069,'C'+str(g),weight='bold',color=navy,size=12)
            for j in range(4):
                x=.062+.232*j
                scene(fig.add_axes([x,by,.22,.146]),g,j)
        bottom('No held-out rows were used to estimate the generator. UMAP is an evaluation-only projection fitted to real features across all five groups.')
        pdf.savefig(fig,dpi=165)
        plt.close(fig)
    f=root/'default'
    y=np.load(f/'group.npy')
    obj=np.load(f/'map.npz')
    real,gen,tag,fold=[obj[k] for k in ['real','generated','kind','fold']]
    obj=np.load(f/'additional.npz')
    ext,extra_fold=obj['xy'],obj['fold']
    joined=np.vstack([real,gen,ext])
    pad=np.ptp(joined,axis=0)*.06
    lo,hi=joined.min(0)-pad,joined.max(0)+pad
    def extra(a,g):
        scene(a,g,0)
        dots(a,ext[extra_fold==g],'#006D75',4,.60)
    fig=plt.figure(figsize=(13.6,14))
    header('Credit   /   Exploratory region conditions','Orange shows the withheld group. The last column uses the training quartiles of the same features used to describe the groups.')
    for j,title in enumerate(['Real split','T2   Exact values','T2   Context regions']):
        fig.text(.062+.311*j,.878,title,color=[navy,colors[1],'#006D75'][j],weight='bold',size=13)
    for g in range(1,6):
        by=.705-(g-1)*.16
        fig.text(.022,by+.069,'C'+str(g),weight='bold',color=navy,size=12)
        a,b,c=[fig.add_axes([.062+.311*j,by,.296,.146]) for j in range(3)]
        scene(a,g,0);scene(b,g,2);extra(c,g)
        r=pd.read_csv(f/f'C{g}/context_eval.csv').iloc[0]
        c.text(.03,.045,f'{r.n:,.0f} synthetic    /    {r.coverage:.1%} coverage',color=navy,fontsize=10,transform=c.transAxes,
               bbox=dict(boxstyle='round,pad=.3',fc='white',ec='none',alpha=.89))
    bottom('Exploratory comparison. Up to 1,200 final rows from 36,000 proposals per fold. Folds C1 and C2 fell short of the target.')
    pdf.savefig(fig,dpi=165);plt.close(fig)
    fig=plt.figure(figsize=(14,4.04))
    for j,title in enumerate(['Real split    /    C5 in orange','T2    /    Exact values','T2    /    Context regions']):
        a=fig.add_axes([.002+.334*j,.012,.326,.85])
        if j<2:scene(a,5,2*j)
        else:extra(a,5)
        fig.text(.006+.334*j,.907,title,color=[navy,colors[1],'#006D75'][j],weight='bold',size=16)
    fig.savefig(f/'compare.png',dpi=175)
    fig.savefig(out/'SJDS_Credit_C5.png',dpi=175)
    plt.close(fig)
