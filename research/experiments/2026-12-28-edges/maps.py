"""Post-generation joint maps. One fit per column, shared between real-only and overlay panels."""
from pathlib import Path
from multiprocessing import get_context
import os
import numpy as np
import pandas as pd
from tables import raw, OUT, SEEDS
from maps_types import REP,DIMS,diagnostic,fig,view
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
COLS=['joint','attributes']
SIZES={'Credit':30000,'Adult':48842,'Shoppers':12330}
LAYERS=[('real','All real rows','#818C96','o',3.6,.49),
        ('base','Type 1   (10,000)','#1676B6','o',3.2,.60),
        ('A','Type 2-A   (5,000)','#8A42AF','D',3.6,.54),
        ('B','Type 2-B   (5,000)','#008B70','^',4.8,.58)]

def folder(n):
    return OUT/n/f'fold{REP[n]}'

def coords(args):
    n,tag=args
    root=folder(n)
    assert (root/'complete').exists()
    dest=root/f'full_{tag}.npz'
    if dest.exists():return
    # raw includes the hidden partition. No hidden indicator enters either UMAP.
    real=raw(n)
    assert len(real)==SIZES[n] and view(n,real).shape[1]==DIMS[n][0]
    orig=Path(os.environ['SRC'])/n
    hidden=np.load(orig/'labels1227.npy')==REP[n]
    assert real.loc[hidden].reset_index(drop=True).equals(pd.read_pickle(orig/f'hidden{REP[n]}.pkl'))
    assert real.loc[~hidden].reset_index(drop=True).equals(pd.read_pickle(orig/f'train{REP[n]}.pkl'))
    base=pd.read_pickle(root/'base.pkl')
    assert len(base)==10000
    parts=[]
    for side in ['A','B']:
        pool=pd.concat([pd.read_pickle(root/side/f'{s}_1.pkl') for s in SEEDS],ignore_index=True)
        assert len(pool)==9000
        parts.append(pool.sample(5000,random_state=1227))
    project=diagnostic.joint if tag=='joint' else diagnostic.attributes
    xy=project(n,real,base,pd.concat(parts,ignore_index=True))
    assert xy.shape==(len(real)+20000,2) and np.isfinite(xy).all()
    np.savez_compressed(dest,real=xy[:-20000],base=xy[-20000:-10000],A=xy[-10000:-5000],B=xy[-5000:])
    print(n,tag,len(real),flush=True)

def fit():
    jobs=[(n,k) for k in ['attributes','joint'] for n in ['Adult','Credit','Shoppers']]
    with get_context('fork').Pool(int(os.getenv('MAP_WORKERS',2))) as pl:
        list(pl.imap_unordered(coords,jobs))


def plot(n):
    width,height=14.25,10.6
    f=plt.figure(figsize=(width,height))
    ink='#152335'
    muted='#3E556C'
    def title(x,y,txt,size,bold=False,color=ink,rotation=0):
        f.text(x/width,1-y/height,txt,size=size,weight='bold' if bold else 'normal',
               color=color,va='center',ha='center',rotation=rotation)
    title(width/2,.33,n+'   ·   Shared UMAP',25,True)
    keys=[Line2D([],[],marker=m,markerfacecolor=c,markeredgewidth=0,markersize=9,ls='none',
                 label=t if k!='real' else f'All real rows   ({SIZES[n]:,})')
          for k,t,c,m,_,_ in LAYERS]
    f.legend(handles=keys,ncol=4,frameon=False,loc='center',bbox_to_anchor=(.5,1-.84/height),
             fontsize=13,handlelength=1.,handletextpad=.4,columnspacing=1.65)
    w,h=6.62,4.13
    info=[]
    for j,tag in enumerate(COLS):
        left=.68+6.77*j
        dim=DIMS[n][j]
        label=['Clustering features','All shared attributes'][j]
        title(left+w/2,1.32,f'{label}   ({dim})',15,True)
        coords=np.load(folder(n)/f'full_{tag}.npz')
        assert list(coords)==[k for k,*_ in LAYERS]
        assert [len(coords[k]) for k in coords]==[SIZES[n],10000,5000,5000]
        xy=np.vstack(list(coords.values()))
        mid=(xy.min(0)+xy.max(0))/2
        span=np.array([w,h])
        margin=max(np.ptp(xy,axis=0)/span)*span*.535
        assert ((np.abs(xy-mid)<margin).all())
        for i in range(2):
            top=1.57+4.28*i
            if not j:title(.32,top+h/2,['All real rows','Real + synthetic'][i],15,True,rotation=90)
            ax=f.add_axes([left/width,1-(top+h)/height,w/width,h/height])
            ax.set(xlim=mid[0]+np.array([-1,1])*margin[0],
                   ylim=mid[1]+np.array([-1,1])*margin[1],aspect='equal',xticks=[],yticks=[])
            for s in ax.spines.values():
                s.set_edgecolor('#657788')
                s.set_linewidth(.76)
            for k,(key,_,color,marker,size,alpha) in enumerate(LAYERS[:1 if i==0 else 4]):
                fig.scatter(ax,coords[key],color,size,alpha,marker,k+1)
            info.append(dict(dataset=n,features=label,count=dim,panel=i+1,real=len(coords['real']),
                             type1=10000*i,type2A=5000*i,type2B=5000*i,
                             left=ax.get_xlim()[0],right=ax.get_xlim()[1],
                             bottom=ax.get_ylim()[0],top=ax.get_ylim()[1]))
    for a,b in [(0,1),(2,3)]:
        assert f.axes[a].get_xlim()==f.axes[b].get_xlim() and f.axes[a].get_ylim()==f.axes[b].get_ylim()
        np.testing.assert_array_equal(f.axes[a].collections[0].get_offsets(),f.axes[b].collections[0].get_offsets())
    title(width/2,10.29,'Each column shares one joint fit. Gray includes the held-out group.'+
          (' September is shown only on the right.' if n=='Credit' else ' The two views use different encodings.'),11,False,muted)
    return f,info

def render():
    info=[]
    with PdfPages(HERE/'Joint_UMAP_by_dataset.pdf') as pdf:
        for n in REP:
            f,rows=plot(n)
            info.extend(rows)
            pdf.savefig(f,dpi=230)
            f.savefig(HERE/'figures'/f'{n}.png',dpi=200)
            plt.close(f)
    pd.DataFrame(info).to_csv(HERE/'results'/'panels.csv',index=False)

if __name__=='__main__':
    fit()
    render()
