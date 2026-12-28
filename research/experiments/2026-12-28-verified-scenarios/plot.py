"""Render every preselected map, with both raw batches and calibrated controls."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
SAVE=HERE/'figures'
SAVE.mkdir(exist_ok=True)
MAPS=Path(os.environ['VIEWS'])
BASIC=Path(os.environ['OUT'])
labels=pd.read_csv(HERE.parent/'2026-12-28-edges/results/groups.csv').set_index(['dataset','fold']).group
metrics=pd.read_csv(HERE/'results/map_metrics.csv').set_index('dataset')
names=['Credit','Adult','Shoppers']
cols={'Credit':23,'Adult':12,'Shoppers':16}
blue='#1c78b4'
purple='#923fb8'
teal='#009777'
navy='#15263e'
muted='#425771'
gray='#8695a7'
font='Noto Sans CJK JP'
serif='DejaVu Serif'
mpl.rcParams.update({'font.family':font,'text.color':navy,'axes.edgecolor':'#899fb5','axes.linewidth':.8,'pdf.fonttype':3})

def axes(fig,rect,x):
    ax=fig.add_axes(rect)
    ax.set_xticks([])
    ax.set_yticks([])
    aspect=fig.get_figwidth()*rect[2]/(fig.get_figheight()*rect[3])
    cx,cy=(x.min(0)+x.max(0))/2
    dx=.544*max(np.ptp(x[:,0]),aspect*np.ptp(x[:,1]))
    ax.set(xlim=(cx-dx,cx+dx),ylim=(cy-dx/aspect,cy+dx/aspect))
    return ax

def dots(ax,z,color,marker='o',size=3,alpha=.34,hull=False):
    if hull:
        v=z[ConvexHull(z).vertices]
        ax.fill(*v.T,color=color,alpha=.036,lw=0,zorder=0)
        ax.plot(*np.vstack([v,v[:1]]).T,c=color,lw=1,ls='-.',alpha=.69,zorder=1)
    ax.scatter(*z.T,c=color,marker=marker,s=size,alpha=alpha,lw=0,zorder=2,rasterized=True)

def legend(fig,y,items,size=13,face=font):
    marks=[Line2D([],[],marker=m,ms=size*.69,color=c,linestyle='None',markeredgewidth=0) for _,m,c in items]
    fig.legend(marks,[s for s,_,_ in items],loc='center',bbox_to_anchor=(.5,y),frameon=False,
               ncol=len(items),handletextpad=.22,columnspacing=1.8,prop={'size':size,'family':face})
def finish(fig,pdf,dest):
    fig.savefig(SAVE/f'{dest}.png',dpi=175)
    pdf.savefig(fig,dpi=165)
    plt.close(fig)

def joint(n,pdf):
    row=metrics.loc[n]
    coord=np.load(MAPS/f'{n}.npz')['joint']
    real,base,a,b=np.split(coord,[-20000,-10000,-5000])
    fig=plt.figure(figsize=(15.6,7.24))
    fig.text(.5,.925,n+'   ·   Shared UMAP',weight='bold',family=serif,size=26,ha='center')
    legend(fig,.842,[('Real Train / Type 1','o',blue),('Type 2-A  ·  Given condition','D',purple),
                     ('Type 2-B  ·  Proposed condition','^',teal)],14.4,serif)
    for j,display in enumerate([f'Real Train   (n = {len(real):,})','Ours   (n = 20,000)']):
        left=.021+.488*j
        fig.text(left+.234,.77,display,weight='bold',size=17.5,ha='center',family=serif)
        ax=axes(fig,[left,.176,.47,.568],coord)
        for sp in ax.spines.values():sp.set_edgecolor(navy)
        if j==0:dots(ax,real,blue,size=3.1,alpha=.33,hull=True)
        else:
            dots(ax,base,blue,size=3.4,hull=True)
            dots(ax,a,purple,'D',3.7,.4,True)
            dots(ax,b,teal,'^',5,.42,True)
    fig.text(.5,.119,f'2-A에서 별도로 가린 조건    {row.condition}   ({row.held_a:,}건)      /      2-B에서 가린 집단    {labels[n,row.fold]}',ha='center',size=12.1,weight='bold')
    fig.text(.5,.073,f'공통 변수 {cols[n]}개로 함께 적합한 지도  ·  Type 1은 10,000행, 2-A와 2-B는 각각 5,000행  ·  점선은 빈 공간도 포함하는 외곽선',ha='center',size=11.3,color=muted)
    fig.text(.5,.033,'왼쪽은 2-B와 파란 Type 1의 학습표다. 2-A는 이 표에서 지정 집단을 추가로 뺐다. 비교용 전체 표본을 표시했으며 검증 보류 건도 포함한다.',ha='center',size=10.9,color=muted)
    finish(fig,pdf,n)

def anchored(n,pdf):
    row=metrics.loc[n]
    data=np.load(MAPS/f'{n}.npz')
    fig=plt.figure(figsize=(14.2,10.3))
    fig.text(.035,.94,f'{n}    /    같은 학습표로 만든 Type 1 위에 투영하면',weight='bold',size=22)
    fig.text(.035,.893,'열별로 해당 Type 1의 10,000행에만 UMAP을 적합했다. 위아래는 같은 좌표다. 실측과 시나리오 합성 행은 나중에 투영했다.',size=12.2,color=muted)
    legend(fig,.848,[('Type 1','o',blue),('가린 실측','o',navy),('Type 2-A','D',purple),('Type 2-B','^',teal)],12.4)
    for j,(side,tag,caption,color,mark) in enumerate([('a','2-A',row.condition,purple,'D'),('b','2-B',labels[n,row.fold],teal,'^')]):
        coord=data[side]
        base,z,held=np.split(coord,[10000,15000])
        left=.036+j*.476
        fig.text(left+.226,.789,f'{tag}   /   {caption}',ha='center',size=13.5,weight='bold',color=color)
        for i in [0,1]:
            ax=axes(fig,[left,.472-i*.328,.45,.302],coord)
            dots(ax,base,blue,size=2.3,alpha=.31)
            if i==0:
                dots(ax,held,navy,size=8 if len(held)<200 else 3.4,alpha=.85 if len(held)<200 else .52)
                label=f'가린 실측 {len(held):,}건'
            else:
                dots(ax,z,color,mark,3 if j==0 else 4,.45)
                label=f'{tag}  5,000행'
            ax.text(.022,.964,label,size=11.7,weight='bold',ha='left',va='top',transform=ax.transAxes,
                    bbox=dict(fc='white',ec='none',alpha=.8,pad=1))
        fig.text(left+.226,.101,f"지도에서 저밀도에 놓인 비율   {row['fixed_'+side]:.1%}",ha='center',size=13,weight='bold',color=color)
    fig.text(.035,.049,'위쪽 실측은 2-A에서 제거한 조건의 전체 행과 2-B에서 제외한 군집의 전체 행이다. 두 열의 실측 범위와 지도는 서로 다르다.',size=11,color=muted)
    fig.text(.035,.018,'비율은 지도에서 Type 1의 30번째 이웃 거리 상위 10%를 기준으로 했다. 실제 추가 복원은 투영 전 특성 공간에서 계산했다.',size=11,color=muted)
    finish(fig,pdf,n+'_fixed')

def standard(pdf):
    fig=plt.figure(figsize=(15,6))
    fig.text(.034,.905,'실험 1   /   기존 분포를 얼마나 재현했는가',size=22,weight='bold')
    legend(fig,.797,[('실제 평가 행','o',gray),('Type 1 · Adaptive DAG','o',blue)])
    for j,n in enumerate(names):
        xy=np.load(BASIC/n/'standard_map.npz')
        train=xy['type1']
        real=xy['real']
        left=.023+j*.324
        fig.text(left+.152,.692,f'{n}   ·   실측 {len(real):,}행',ha='center',size=14.3,weight='bold')
        ax=axes(fig,[left,.137,.306,.522],np.vstack([train,real]))
        dots(ax,real,gray,size=4.8,alpha=.60)
        dots(ax,train,blue,size=2.1,alpha=.35)
    fig.text(.035,.051,'기존 벤치마크의 각 Type 1 합성표 10,000행에 적합한 뒤 해당 실측을 투영했다. 군집을 하나씩 가리는 실험과는 평가 분할이 다르다.',size=11.5,color=muted)
    finish(fig,pdf,'Type1')

if __name__=='__main__':
    with PdfPages(HERE/'Shared_UMAP.pdf') as pdf:
        for n in names:joint(n,pdf)
        for n in names:anchored(n,pdf)
        standard(pdf)
