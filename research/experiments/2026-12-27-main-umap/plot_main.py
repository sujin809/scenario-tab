"""Make publication panels on the same unmodified embedding and limits for both sides."""
from pathlib import Path
import os
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
from scipy.spatial import ConvexHull
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
DEST=Path(os.environ['MAIN_OUT'])
FIG=HERE/'figures'
FIG.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'Liberation Serif','pdf.fonttype':42,'svg.fonttype':'path',
                     'axes.linewidth':.95,'figure.facecolor':'white','savefig.facecolor':'white',
                     'mathtext.fontset':'stix','axes.edgecolor':'#15181b'})
INK='#0a0d12'
BLUE='#2078b6'
PURPLE='#934abc'
GREEN='#009b82'
def load(row):
    with np.load(DEST/row.dataset/f'fold{row.fold}/shared.npz') as f:
        a=dict(f)
    assert len(a['real'])==row.train and len(a['type1'])==row.type1 and len(a['type2'])==row.type2
    assert a['unseen'].sum()==row.unseen
    return a

def boundary(ax,xy,color):
    if len(xy)<3:return
    line=xy[ConvexHull(xy).vertices]
    line=np.vstack([line,line[0]])
    ax.fill(*line.T,color=color,alpha=.052,lw=0,zorder=1)
    ax.plot(*line.T,color=color,ls=(0,(6,1.7,1,1.7)),alpha=.73,lw=.92,zorder=2)

def points(ax,xy,color,shape,size,alpha,level):
    if len(xy):
        ax.scatter(*xy.T,marker=shape,s=size,c=color,alpha=alpha,edgecolors='none',
                   linewidths=0,zorder=level,rasterized=True)
def render(row,split=False,supplement=False,sheet=None,index=0,arrays=None,labels=None):
    a=load(row) if arrays is None else arrays
    u=a['unseen']
    real,t1,t2=a['real'],a['type1'],a['type2']
    # Panels have the same physical dimensions and the same limits. No stretch, jitter or clipping.
    all_xy=np.vstack([real,t1,t2])
    lo=all_xy.min(0); hi=all_xy.max(0)
    cx,cy=(lo+hi)/2
    width,height=14.0,6.02
    gutter=.23; margin=.14
    w=(width-2*margin-gutter)/2
    h=4.32
    scale=max((hi[0]-lo[0])/w,(hi[1]-lo[1])/h)*1.10
    fig=plt.figure(figsize=(width,height+(.43 if supplement else 0))) if sheet is None else sheet
    height=fig.get_figheight()
    bottom=.15+(.43 if supplement else 0)
    if sheet is not None:bottom=.17+5.04*(2-index)
    left,right=[fig.add_axes([(margin+i*(w+gutter))/width,bottom/height,w/width,h/height]) for i in range(2)]
    for ax in (left,right):
        ax.set(xticks=[],yticks=[],xlim=(cx-w*scale/2,cx+w*scale/2),ylim=(cy-h*scale/2,cy+h*scale/2))
        ax.set_aspect('equal',adjustable='box')
    if not index:
        title=row.dataset+'   ·   Shared UMAP' if sheet is None else 'Shared UMAP'
        fig.text(.5,1-.29/height,title,size=25,weight='bold',ha='center',va='center',color=INK)
    if sheet is not None:
        fig.text(.012,(bottom+h+.19)/height,row.dataset,ha='left',va='center',color=INK,weight='bold',size=19)
    left.set_title(f'Real Train    (n = {len(real):,})',size=18 if sheet is None else 16,weight='bold',pad=7,color=INK)
    right.set_title(f'Ours    (n = {len(t1)+len(t2):,})',size=18 if sheet is None else 16,weight='bold',pad=7,color=INK)
    tags=[(BLUE,'o','Real Train / Type 1')]
    if split:
        tags.extend([(PURPLE,'D','Type 2 · Observed conditions'),(GREEN,'^','Type 2 · Unseen conditions')])
    else:
        tags.append((PURPLE,'D','Type 2 · Scenario-guided'))
    if labels is not None:
        assert len(tags)==len(labels)
        tags=[(color,symbol,label) for (color,symbol,_),label in zip(tags,labels)]
    if not index:fig.legend([Line2D([],[],ls='',marker=m,mec='none',mfc=c,markersize=9.7 if m!='D' else 8.7) for c,m,x in tags],
               [x for c,m,x in tags],loc='center',bbox_to_anchor=(.5,1-.80/height),frameon=False,ncol=len(tags),
               fontsize=15.5,columnspacing=2.2,handlelength=1.2,handletextpad=.60,borderpad=0,labelcolor=INK)
    boundary(left,real,BLUE)
    boundary(right,t1,BLUE)
    points(left,real,BLUE,'o',4.5 if len(real)<15000 else 3.2,.26 if len(real)<15000 else .19,3)
    many=len(t1)>6000
    points(right,t1,BLUE,'o',4.6 if many else 7.3,.31 if many else .5,3)
    if split:
        boundary(right,t2[~u],PURPLE)
        boundary(right,t2[u],GREEN)
        points(right,t2[~u],PURPLE,'D',4.35 if many else 6.3,.31 if many else .39,4)
        points(right,t2[u],GREEN,'^',6.2 if many else 9.3,.38 if many else .50,5)
    else:
        boundary(right,t2,PURPLE)
        points(right,t2,PURPLE,'D',4.45 if many else 5.4,.31 if many else .36,4)
    if supplement:
        local=Path(os.environ['KRFONT'])/'krRegular.otf'
        font=FontProperties(fname=local if local.is_file() else '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
        msg=f'가린 실측 집단   ·   {row.group}            Type 1   {row.type1:,}행            Type 2   {row.type2:,}행'
        if split:msg+=f'     (학습 관측 조건  {row.type2-row.unseen:,}행,  미관측 조건  {row.unseen:,}행)'
        fig.text(.5,.226/height,msg,fontproperties=font,size=11.6,ha='center',va='center',color='#233c50')
    assert left.get_xlim()==right.get_xlim() and left.get_ylim()==right.get_ylim()
    return fig

def main():
    table=pd.read_csv(HERE/'results/panels.csv')
    primary=table[table['main']].set_index('dataset').loc[['Credit','Adult','Shoppers']].reset_index()
    sheet=plt.figure(figsize=(14,16.25))
    for i,row in enumerate(primary.itertuples()):
        render(row,split=True,sheet=sheet,index=i)
    sheet.savefig(HERE/'Main_figure.pdf',dpi=320)
    sheet.savefig(FIG/'Main_figure.png',dpi=210)
    plt.close(sheet)
    for split,family in [(False,'Shared_UMAP'),(True,'Shared_UMAP_conditions')]:
        with PdfPages(HERE/(family+'.pdf')) as pdf:
            for row in primary.itertuples():
                fig=render(row,split)
                pdf.savefig(fig,dpi=320)
                fig.savefig(FIG/f'{row.dataset}_{family}.png',dpi=300)
                plt.close(fig)
        print(family,flush=True)
    with mpl.rc_context({'pdf.fonttype':3}), PdfPages(HERE/'Shared_UMAP_all_splits.pdf') as pdf:
        for row in table.itertuples():
            fig=render(row,supplement=True)
            pdf.savefig(fig,dpi=220)
            plt.close(fig)
if __name__=='__main__':main()
