"""Figures use the exact same rows within each pair. Never filter by the projection."""
import time,os
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import pandas as pd
from tables import OUT,SEEDS
from common_split import DATA,view
import diagnostic
import main_figure as fig
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
diagnostic.observed=view
ROOT=Path(__file__).parent
REP={'Credit':0,'Adult':0,'Shoppers':2}
DIMS={'Credit':(20,23),'Adult':(12,12),'Shoppers':(16,16)}
LAYERS=[('Training data','#828D96','o',4.2,.38),('Type 1  (10,000)','#1478BD','o',2.8,.53),
        ('Type 2-A  (5,000)','#8E40AE','D',3.3,.54),('Type 2-B  (5,000)','#008B71','^',4.2,.60)]
def coords(job):
    name,tag=job
    fold=REP[name]
    folder=OUT/name/f'fold{fold}'
    target=folder/f'{tag}.npz'
    if target.exists():return
    for i in range(600):
        if (folder/'adjustment.csv').exists():break
        time.sleep(2)
    r=pd.read_pickle(DATA/name/f'train{fold}.pkl')
    b=pd.read_pickle(folder/'base.pkl')
    parts=[]
    for side in ['A','B']:
        v=pd.concat([pd.read_pickle(folder/side/f'{seed}_1.pkl') for seed in SEEDS],ignore_index=True)
        parts.append(v.sample(5000,random_state=1227))
    method=diagnostic.joint if tag=='joint' else diagnostic.attributes
    xy=method(name,r,b,pd.concat(parts,ignore_index=True))
    assert np.isfinite(xy).all() and len(xy)==len(r)+20000
    np.savez_compressed(target,real=xy[:-20000],base=xy[-20000:-10000],A=xy[-10000:-5000],B=xy[-5000:])
    print(name,tag,flush=True)

def plot(names,separate=False):
    height=1.62+5.14*len(names)
    f=plt.figure(figsize=(13.2,height))
    def title(text,x,y,size,bold=True):
        f.text(x/13.2,1-y/height,text,size=size,weight='bold' if bold else 'normal',va='center',ha='center')
    title('Joint UMAP' if len(names)>1 else names[0]+'   ·   Joint UMAP',6.6,.29,23)
    h=[Line2D([],[],marker=m,markerfacecolor=c,markeredgewidth=0,markersize=9,ls='none',label=t) for t,c,m,_,_ in LAYERS]
    f.legend(handles=h,ncol=4,frameon=False,loc='center',bbox_to_anchor=(.5,1-.79/height),fontsize=13,handletextpad=.18,columnspacing=1.36)
    for i,n in enumerate(names):
        top=1.23+i*5.14
        for j,tag in enumerate(['joint','attributes']):
            data=np.load(OUT/n/f'fold{REP[n]}'/f'{tag}.npz')
            if not j:title((n+'   ·   ' if len(names)>1 else '')+f"{len(data['real']):,} real training rows",6.6,top+.05,14,len(names)>1)
            title((['Clustering features','All shared attributes'][j]+f'  ({DIMS[n][j]})'+('  ·  incl. September' if j and n=='Credit' else '')),3.315+6.57*j,top+.42,14)
            ax=f.add_axes([(.14+6.57*j)/13.2,1-(top+4.89)/height,6.35/13.2,4.26/height])
            xy=np.vstack(list(data.values()))
            center=(xy.min(0)+xy.max(0))/2
            span=np.array([6.35,4.26])
            full=max(np.ptp(xy,axis=0)/span)*span*.55
            ax.set(xlim=center[0]+np.array([-1,1])*full[0],ylim=center[1]+np.array([-1,1])*full[1],
                   aspect='equal',xticks=[],yticks=[])
            for k,key in enumerate(['real','base','A','B']):
                _,c,m,size,alpha=LAYERS[k]
                fig.scatter(ax,data[key],c,size,alpha,m,k+1)
    title('Each pair uses the same rows. Coordinates are fitted separately. Held-out rows are excluded.',6.6,height-.25,11,False)
    return f

if __name__=='__main__':
    jobs=[(n,k) for n in REP for k in ['attributes','joint']]
    with get_context('fork').Pool(int(os.environ.get('MAP_WORKERS',2))) as pl:list(pl.imap_unordered(coords,jobs))
    with PdfPages(ROOT/'Joint_UMAP_by_dataset.pdf') as pdf:
        for n in REP:
            f=plot([n])
            pdf.savefig(f,dpi=230)
            f.savefig(ROOT/'figures'/f'{n}.png',dpi=180)
            plt.close(f)
    f=plot(list(REP))
    f.savefig(ROOT/'figures'/'Joint_UMAP.png',dpi=175)
    plt.close(f)
