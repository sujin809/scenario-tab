"""Three balanced figures and a same-scale visual control. Use only saved coordinates."""
from pathlib import Path
import os
import numpy as np
from plot_main import render,plt,points,boundary,BLUE,PURPLE,GREEN,INK,Line2D,PdfPages,pd
ROOT=Path(__file__).resolve().parent
LOW=Path(os.environ['LOW'])
FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
tags=['Real Train / Type 1','Type 2 · Other regions','Type 2 · Low Type 1 density']
def read(n):
    with np.load(LOW/n/'figure.npz') as f:a=dict(f)
    a['unseen']=a.pop('low')
    assert len(a['type1'])==len(a['type2'])==len(a['unseen'])==10000
    return a

def comparison(row,a,pdf):
    # The same 10k basic points in each panel. The added 10k vary by method.
    n=row.dataset
    f=plt.figure(figsize=(14,10.4))
    f.text(.5,.963,n+'   ·   Shared UMAP',size=23,weight='bold',ha='center',color=INK)
    legend=[('o',BLUE,'Original Type 1'),('D',PURPLE,'Additional samples'),('^',GREEN,'Additional samples in low-density regions')]
    f.legend([Line2D([],[],ls='',marker=m,mec='none',mfc=c,markersize=9) for m,c,_ in legend],
             [label for _,_,label in legend],loc='center',bbox_to_anchor=(.5,.922),ncol=3,frameon=False,fontsize=14)
    path=LOW/n
    first=a['type1']
    arr=[np.load(path/(k+'.npy')) for k in ['extra','uniform','absent','sparse']]
    lo=np.vstack([first,*arr]).min(0);hi=np.vstack([first,*arr]).max(0)
    cx,cy=(hi+lo)/2
    w,h=6.60,3.89
    scale=max((hi[0]-lo[0])/w,(hi[1]-lo[1])/h)*1.10
    from scipy.spatial import cKDTree
    tree=cKDTree(first)
    table=pd.read_csv(ROOT/'results/selection.csv')
    cuts=table[table.dataset==n].reset_index(drop=True)
    names=['More Type 1','All scenarios','Unseen conditions only','Unseen conditions, low density first']
    for i,arr_xy in enumerate(arr):
        low=tree.query(arr_xy,k=[30])[0].ravel()>=cuts.radius.iloc[i]
        assert low.sum()==cuts.low_count.iloc[i]
        ax=f.add_axes([(.24+6.91*(i%2))/14,(.30+4.46*(1-i//2))/10.4,w/14,h/10.4])
        ax.set(aspect='equal',xticks=[],yticks=[],xlim=(cx-w*scale/2,cx+w*scale/2),ylim=(cy-h*scale/2,cy+h*scale/2))
        ax.set_title(f'{names[i]}   ·   {low.mean():.1%}',weight='bold',size=15,pad=7)
        boundary(ax,first,BLUE)
        points(ax,first,BLUE,'o',4.2,.27,3)
        points(ax,arr_xy[~low],PURPLE,'D',4.0,.31,4)
        points(ax,arr_xy[low],GREEN,'^',6.2,.44,5)
    f.text(.5,.008,'Each panel contains 10,000 original and 10,000 additional samples. Percentages refer to the share of additional samples in low-density regions.',size=11,ha='center')
    pdf.savefig(f,dpi=230)
    plt.close(f)
if __name__=='__main__':
    table=pd.read_csv(ROOT.parent/'2026-12-27-main-umap/results/panels.csv')
    primary=table[table.main].set_index('dataset').loc[['Credit','Adult','Shoppers']].reset_index()
    arrays={n:read(n) for n in primary.dataset}
    sheet=plt.figure(figsize=(14,16.25))
    for i,row in enumerate(primary.itertuples()):
        render(row,split=True,sheet=sheet,index=i,arrays=arrays[row.dataset],labels=tags)
    sheet.savefig(ROOT/'Main_20000.pdf',dpi=300)
    sheet.savefig(FIG/'Main_20000.png',dpi=210)
    plt.close(sheet)
    for split,file in [(True,'Shared_UMAP_20000'),(False,'Shared_UMAP_two_types')]:
        with PdfPages(ROOT/(file+'.pdf')) as pdf:
            for row in primary.itertuples():
                f=render(row,split=split,arrays=arrays[row.dataset],labels=tags if split else None)
                pdf.savefig(f,dpi=300)
                f.savefig(FIG/f'{row.dataset}_{file}.png',dpi=300)
                plt.close(f)
    with PdfPages(ROOT/'Density_comparison.pdf') as pdf:
        for row in primary.itertuples():comparison(row,arrays[row.dataset],pdf)
