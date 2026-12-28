"""Joint, fixed and four-panel views of the same independently proposed scenarios."""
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
metrics=pd.read_csv(HERE/'results/map_metrics.csv').set_index(['dataset','view'])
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
    row=metrics.loc[n,'train']
    z=np.load(MAPS/f'{n}_train.npz')
    real,a,b=z['real'],z['type1'],z['type2']
    fig=plt.figure(figsize=(15.6,7.24))
    fig.text(.5,.925,n+'   ·   Shared UMAP',weight='bold',family=serif,size=26,ha='center')
    legend(fig,.842,[('Real Train / Type 1','o',blue),('Scenario expansion / Type 2','D',purple)],14.4,serif)
    for j,display in enumerate([f'Real Train   (n = {len(real):,})','Ours   (n = 20,000)']):
        left=.021+.488*j
        fig.text(left+.234,.77,display,weight='bold',size=17.5,ha='center',family=serif)
        ax=axes(fig,[left,.176,.47,.568],np.vstack([real,a,b]))
        for sp in ax.spines.values():sp.set_edgecolor(navy)
        if j==0:dots(ax,real,blue,size=3.1,alpha=.34,hull=True)
        else:
            dots(ax,a,blue,size=3.4,hull=True)
            dots(ax,b,purple,'D',3.6,.35,True)
    fig.text(.5,.116,f'가린 집단    {labels[n,row.fold]}      /      학습표만 보고 제안한 시나리오      /      Type 1과 Type 2 각각 10,000행',ha='center',size=12.2,weight='bold')
    fig.text(.5,.073,f'공통 변수 {cols[n]}개를 사용해 양쪽을 한 번에 적합했다. 점선은 빈 공간도 포함하는 외곽선이다. 설명 검증을 보류한 조건도 포함했다.',ha='center',size=11.2,color=muted)
    fig.text(.5,.033,'점의 위치는 투영 방법에 따라 달라진다. 가린 실제 사례의 추가 복원은 투영 전 변수들로 판정했다.',ha='center',size=11.1,color=muted)
    finish(fig,pdf,n)

def anchored(n,pdf):
    row=metrics.loc[n,'fixed']
    z=np.load(MAPS/f'{n}_fixed.npz')
    a,b,c=z['type1'],z['type2'],z['real'][z['hidden']]
    fig=plt.figure(figsize=(15,7.5))
    fig.text(.032,.916,f'{n}    /    Type 1의 좌표를 고정한 뒤 투영한 결과',weight='bold',size=22)
    fig.text(.032,.853,f'학습에서 제외한 집단     {labels[n,row.fold]}     ·     실측 {len(c):,}행',size=12.8,color=muted)
    legend(fig,.783,[('Type 1','o',blue),('가린 실측','o',navy),('Type 2','D',purple)],13.2)
    for j,tag in enumerate(['가린 실제 집단의 위치','시나리오에 따라 생성한 집단의 위치']):
        left=.031+.479*j
        fig.text(left+.23,.707,tag,size=15,ha='center',weight='bold')
        ax=axes(fig,[left,.147,.46,.528],np.vstack([a,b,c]))
        dots(ax,a,blue,size=2.7,alpha=.32)
        if j:dots(ax,b,purple,'D',3.1,.38)
        else:dots(ax,c,navy,size=3.8,alpha=.5)
    fig.text(.5,.087,f'Type 1과 Type 2 각각 10,000행    /    지도에서 Type 1의 저밀도 영역에 놓인 Type 2 비율    {row.low_map:.1%}',weight='bold',size=12.6,ha='center')
    fig.text(.5,.035,'Type 1에만 적합한 좌표를 공유한다. 양쪽 모두 군집을 정할 때 쓴 변수로 투영했다. 저밀도는 지도 위 30번째 이웃 거리 상위 10% 기준이다.',color=muted,size=11.3,ha='center')
    finish(fig,pdf,n+'_fixed')

def four(n,pdf):
    row=metrics.loc[n,'cluster']
    fig=plt.figure(figsize=(14.6,10.8))
    fig.text(.035,.949,f'{n}    /    전체 실제 데이터 위에 합성 행을 겹쳐 보면',weight='bold',size=21)
    fig.text(.035,.906,f'제외한 집단    {labels[n,row.fold]}     ·     회색은 학습에서 제외한 집단까지 포함한다.',size=12.3,color=muted)
    legend(fig,.862,[(f'전체 실측  {row.real:,.0f}행','o',gray),('Type 1  10,000행','o',blue),('Type 2  10,000행','D',purple)],12.6)
    for i,tag in enumerate(['cluster','all']):
        z=np.load(MAPS/f'{n}_{tag}.npz')
        r,a,b=z['real'],z['type1'],z['type2']
        left=.115+i*.432
        title=(f'군집 구성 변수  {20 if n=="Credit" else cols[n]}개' if i==0 else f'전체 공통 변수  {cols[n]}개')
        fig.text(left+.209,.807,title,size=15.1,weight='bold',ha='center')
        for j in (0,1):
            ax=axes(fig,[left,.466-j*.337,.418,.32],np.vstack([r,a,b]))
            dots(ax,r,gray,size=3.5,alpha=.49)
            if j:
                dots(ax,a,blue,size=3.1,alpha=.5)
                dots(ax,b,purple,'D',3.5,.42)
    for j,label in enumerate(['전체 실측','전체 실측\n+ 합성 행']):
        fig.text(.059,.626-.337*j,label,weight='bold',size=13.4,va='center',ha='center',linespacing=1.65)
    note=('오른쪽은 9월의 상환 상태, 청구액, 납부액을 추가했다.' if n=='Credit' else '양쪽 변수 목록은 같다. 거리 계산과 중복 처리 방식이 다르다.')
    fig.text(.5,.075,'각 열의 위아래는 같은 좌표를 쓴다. '+note,ha='center',size=11.8,weight='bold')
    fig.text(.5,.033,'각 열에서 모든 실측과 두 합성표를 함께 적합했다. 가린 집단을 모른 채 제안한 모든 명세를 해당 분할의 생성 비중대로 그렸다.',ha='center',size=11.1,color=muted)
    finish(fig,pdf,n+'_all')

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
    with PdfPages(HERE/'All_real_UMAP.pdf') as pdf:
        for n in names:four(n,pdf)
