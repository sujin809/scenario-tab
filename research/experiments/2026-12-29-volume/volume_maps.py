"""Four aligned panels, with the exact set difference highlighted on the right."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/'2026-12-28-observed'/'results'
PRIVATE = Path(os.environ['VOLUME'])
CACHE = Path(os.environ['CHECK'])
FIG = HERE/'figures'
NAMES = ['Credit','Adult','Shoppers']
INK, MID, RULE, GRAY = '#122943','#4b6177','#d6e0ea','#96a6b8'
ORANGE, BLUE, PURPLE, GREEN = '#e66613','#1978b4','#8737b0','#008368'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','text.color':INK,'axes.edgecolor':RULE,
                     'axes.linewidth':.8,'pdf.fonttype':3,'axes.facecolor':'#ffffff'})


def text(f,x,y,s,pt=12,color=INK,bold=False,align='left'):
    f.text(x,y,s,ha=align,va='center',fontsize=pt,color=color,weight='bold' if bold else 'normal')


def rule(f,x,y,w,c=RULE,h=.0009):
    f.add_artist(Rectangle((x,y),w,h,transform=f.transFigure,facecolor=c,lw=0))


def legend(f,y,fontsize):
    items=[('학습 실측',GRAY,'o'),('가린 실측',ORANGE,'o'),('Type 1 합성',BLUE,'o'),
           ('Type 2 합성',PURPLE,'D'),('Type 2만 도달한 실측',GREEN,'o')]
    marks=[Line2D([],[],marker=m,ms=fontsize*.72,linestyle='None',color=c,markeredgewidth=0)
           for _,c,m in items]
    f.legend(marks,[s for s,_,_ in items],loc='center',bbox_to_anchor=(.5,y),
             frameon=False,ncol=5,handletextpad=.1,columnspacing=1.6,fontsize=fontsize)


def dots(ax,xy,c,size,alpha,marker='o'):
    if len(xy):
        ax.scatter(*xy.T,c=c,s=size,alpha=alpha,marker=marker,edgecolors='none',rasterized=True)


def panels(f,box,limits):
    ax=f.add_axes(box)
    center=(limits.max(axis=0)+limits.min(axis=0))/2
    ratio=box[2]*f.get_figwidth()/(box[3]*f.get_figheight())
    radius=max(np.ptp(limits[:,0])/ratio,np.ptp(limits[:,1]))*.545
    ax.set(xticks=[],yticks=[],xlim=center[0]+np.array([-1,1])*radius*ratio,
           ylim=center[1]+np.array([-1,1])*radius)
    return ax


def table(name,budget):
    if budget==9000:
        t=pd.read_csv(PREV/'folds.csv')
    else:
        t=pd.read_csv(HERE/'results/coverage.csv')
    return t.query('dataset==@name and per_type==@budget').sort_values('fold')


def data(name,budget,shared=False):
    path=Path(os.environ['NEXT'])/'shared-masks'/f'{name}.npz' if shared else CACHE/f'{name}_fixed.npz'
    z=np.load(path)
    real,labels,syn=z['real'],z['labels'],z['synth']
    assert syn.shape==(5,2,9000,2)
    np.testing.assert_array_equal(labels,np.load(Path(os.environ['SRC'])/name/'labels1227.npy'))
    if not shared:
        np.testing.assert_array_equal(real,np.load(Path(os.environ['SRC'])/name/'layout.npy'))
    if budget>9000:
        added=np.stack([np.load(PRIVATE/f'{name}_{g}'/'projected.npy') for g in range(5)])
        syn=np.concatenate([syn,added],axis=2)
    return real,labels,syn


def marks(r):
    key=f'{r.dataset}_{r.fold}'
    if r.per_type==9000:
        hits=np.load(CACHE/f'{key}_hits.npz')
        a,b=hits['type1'],hits['type2']
    else:
        hits=np.load(PRIVATE/key/'batches.npz')
        a,b=[hits[k][:r.per_type//3000].any(axis=0) for k in ['type1','type2']]
    assert len(a)==r.hidden and (a.sum(),b.sum(),(b&~a).sum())==(r.type1,r.type2,r.type2_only)
    return b&~a


def layer(ax,k,r,real,labels,syn,zoom=False):
    mask=labels==r.fold
    held=real[mask]
    scale=1.4 if zoom else 1
    assert len(held)==r.hidden
    if k==3:
        # The backdrop contains all real rows, so joint hits never look like misses.
        dots(ax,real,'#b6c2ce',1.55*scale,.28)
        xy=held[marks(r)]
        dots(ax,xy,'white',8*scale,.78)
        dots(ax,xy,GREEN,4.6*scale,.85)
    else:
        dots(ax,real[~mask],GRAY,1.35*scale,.25)
        dots(ax,held,ORANGE,2.7*scale,.51)
        if k:
            z=syn[r.fold,k-1,:r.per_type]
            assert len(z)==r.per_type
            dots(ax,z,BLUE if k==1 else PURPLE,1.45*scale,.36,'o' if k==1 else 'D')


def caption(r,k):
    if k==0:
        return f'가린 실측  {r.hidden:,}건'
    if k==3:
        return f'{r.type2_only:,}건  ·  {r.type2_only/r.hidden:.1%}'
    n=r.type1 if k==1 else r.type2
    return f'{n:,}건  ·  {n/r.hidden:.1%}'


HEAD=['학습에서 가린 군집','Type 1을 겹친 결과','Type 2를 겹친 결과','Type 2만 도달한 실측']
COL=[ORANGE,BLUE,PURPLE,GREEN]


def grid(name,budget,pdf,shared=False):
    real,labels,syn=data(name,budget,shared)
    limits=np.vstack([real,syn.reshape(-1,2)])
    if not shared and budget==9000 and all((PRIVATE/f'{name}_{g}'/'projected.npy').exists() for g in range(5)):
        limits=np.vstack([limits,*[np.load(PRIVATE/f'{name}_{g}'/'projected.npy').reshape(-1,2) for g in range(5)]])
    t=table(name,budget)
    f=plt.figure(figsize=(14.8,15.6 if not shared else 11.4))
    text(f,.026,.966,f'{name}   /   가린 군집에서 Type 2만 도달한 실제 사례',22,INK,True)
    tag='대표 Shared UMAP' if shared else '군집을 나눈 UMAP'
    text(f,.975,.965,f'{tag}    ·    유형별 {budget:,}행',13,MID,True,'right')
    text(f,.026,.931,f'각 줄마다 다른 군집을 하나씩 가렸다.  마지막 열의 초록색은 가린 실측 {t.hidden.sum():,}건 중 Type 1이 놓치고 Type 2가 도달한 {t.type2_only.sum():,}건이다.',13.1,MID)
    legend(f,.895,12)
    left,step,w=.228,.1885,.179
    text(f,.026,.854,'가린 군집의 특징',13,INK,True)
    for k in range(4):
        text(f,left+k*step+w/2,.854,HEAD[k],12.5,COL[k],True,'center')
        rule(f,left+k*step,.837,w,COL[k],.0024)
    rule(f,.025,.837,.192,INK,.0024)
    for r in t.itertuples():
        top=.832-r.fold*.153
        mid=top-.062
        import textwrap
        title='\n'.join(textwrap.wrap(r.group,14,break_long_words=False))
        text(f,.026,mid+.017,title,13.5,INK,True)
        text(f,.026,mid-.026,f'두 유형 모두 도달  {r.both:,}건',11.2,MID)
        for k in range(4):
            ax=panels(f,[left+k*step,top-.119,w,.116],limits)
            layer(ax,k,r,real,labels,syn)
            text(f,left+k*step+w/2,top-.133,caption(r,k),11.5,COL[k],True,'center')
        rule(f,.025,top-.150,.949)
    text(f,.026,.054,'비율은 가린 군집 전체를 기준으로 계산했다. 마지막 열의 회색은 위치를 보여 주는 전체 실측이며, 초록색은 Type 1과 겹친 사례를 제외했다.',11.1,MID)
    text(f,.026,.029,'화면에서 점이 겹쳐도 실제 특성이 다를 수 있다. 도달 여부는 UMAP 투영 전의 변수 거리와 주변에 같은 군집이 얼마나 많은지로 판정했다.',11.1,MID)
    suffix='shared' if shared else str(budget)
    f.savefig(FIG/f'{name}_{suffix}.png',dpi=166)
    pdf.savefig(f,dpi=164)
    plt.close(f)


if __name__=='__main__':
    for mode in sys.argv[1:] or ['shared','9000','30000']:
        with PdfPages(f'Only_Type2_{mode}.pdf') as pdf:
            for name in NAMES:
                grid(name,9000 if mode=='shared' else int(mode),pdf,mode=='shared')
                print(name,mode,flush=True)
