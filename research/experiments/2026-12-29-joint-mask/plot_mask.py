"""Two views on the same frozen map. Only the viewport changes for close-ups."""
import runpy
import numpy as np
import pandas as pd
from split_data import HERE,ROOT,SOURCE,NAMES
# Import the previous figure's style without shadowing the generator's draw.py.
style=runpy.run_path(str(SOURCE/'draw.py'))
INK,MUTED,EDGE,BLUE,PURPLE,GREEN,plt,PdfPages,AXES=(
    style[k] for k in 'INK MUTED EDGE BLUE PURPLE GREEN plt PdfPages AXES'.split()
)
from matplotlib.lines import Line2D

ORANGE='#db5c0d'
GRAY='#92a4b3'
ASPECT=1.78
OUT=HERE/'figures'


def window(n,x,zoom):
    b=AXES.loc[n]
    if not zoom:
        return b.xmin,b.xmax,b.ymin,b.ymax
    w,h=np.ptp(x,axis=0)
    x0,y0=(x.max(axis=0)+x.min(axis=0))/2
    r=max(w/ASPECT,h)*.55
    return x0-r*ASPECT,x0+r*ASPECT,y0-r,y0+r


def boundary(centers,i,limits):
    a,b,c,d=limits
    x,y=np.meshgrid(np.linspace(a,b,240),np.linspace(c,d,136))
    dist=((np.stack((x,y),axis=-1)[:,:,None,:]-centers)**2).sum(axis=3)
    delta=dist[:,:,i]-np.delete(dist,i,axis=2).min(axis=2)
    return x,y,delta


def dots(ax,x,color,size,opacity):
    if len(x):
        ax.scatter(*x.T,s=size,c=color,alpha=opacity,lw=0,edgecolors='none',rasterized=True)


def page(n,zoom):
    z=np.load(ROOT/f'{n}_split.npz')
    meta=pd.read_csv(HERE/'results/splits.csv').query('dataset==@n')
    scores=pd.read_csv(HERE/'results/scores.csv').query('dataset==@n').set_index('fold')
    fig=plt.figure(figsize=(17,14),facecolor='white')
    def text(x,y,s,size=12,color=INK,bold=False,anchor='left'):
        fig.text(x,y,s,fontsize=size,color=color,weight='bold' if bold else 'normal',
                 ha=anchor,va='center')
    text(.028,.967,n+'   /   '+('가린 군집의 실제 행을 얼마나 덮었나' if zoom else '한 군집씩 제외하고 나머지 네 군집으로 생성한 결과'),24,INK,True)
    text(.969,.965,'SHARED  UMAP     /     '+('확대' if zoom else '전체'),13,GREEN,True,'right')
    text(.028,.927,'각 줄은 별도 학습 결과다. 군집 이름은 그 안에서 자주 나타난 특징을 요약했다. 각 분할에서 Type 1과 Type 2를 30,000행씩 생성했다.',13,MUTED)
    if zoom:
        columns=['가린 실측','영역 안의 Type 2','지도에서 Type 2와 가까운 실측','원래 변수에서 Type 2와 가까운 실측']
        keys=[('가린 실측',ORANGE),('영역 안의 Type 2',PURPLE),('해당 기준으로 도달한 실측',GREEN),('도달하지 못한 실측',GRAY)]
    else:
        columns=['학습에서 제외한 군집','Type 1을 겹친 경우','Type 2를 겹친 경우','Type 2만 복원한 실측']
        keys=[('학습에 쓴 실측',GRAY),('가린 실측',ORANGE),('Type 1',BLUE),('Type 2',PURPLE),('Type 2만 복원한 실측',GREEN)]
    fig.legend([Line2D([],[],marker='o',ls='',ms=9,c=c) for _,c in keys],[k for k,_ in keys],
               loc='center',bbox_to_anchor=(.57,.891),ncol=len(keys),frameon=False,fontsize=13,
               columnspacing=2.8,handlelength=.8)
    fig.add_artist(Line2D([.028,.972],[.87,.87],transform=fig.transFigure,color=INK,lw=1.2))
    w=.193
    height=w*17/14/ASPECT
    left=[.174+j*.202 for j in range(4)]
    text(.028,.849,'군집의 대표 특징',13,INK,True)
    for l,h in zip(left,columns):text(l+w/2,.849,h,12.3,INK,True,'center')
    for item in meta.itertuples():
        i=item.fold
        rec=scores.loc[i]
        base=ROOT/f'{n}_{i}'
        idx=np.load(base/'indices.npz')
        train=z['real'][idx['train']]
        held=z['real'][idx['test']]
        hit=np.load(base/'reached.npz')
        two=np.load(base/'two_xy.npy')
        inside=(((two[:,None]-z['centers'])**2).sum(axis=2).argmin(axis=1)==i)
        assert inside.sum()==rec.two_inside
        map_limits=window(n,np.vstack([held,two[inside]]),zoom)
        curve=boundary(z['centers'],i,map_limits)
        y=.83-i*.152-height
        text(.028,y+.098,item.region,11,MUTED)
        text(.028,y+.072,item.trait,11.8,INK,True)
        text(.028,y+.048,f'가린 실측  {item.held:,}건',11,INK)
        text(.028,y+.026,f'학습 실측  {item.train:,}건',11,MUTED)
        for j,l in enumerate(left):
            ax=fig.add_axes([l,y+.009,w,height])
            ax.set(xlim=map_limits[:2],ylim=map_limits[2:],xticks=[],yticks=[],facecolor='#fcfdfe')
            for s in ax.spines.values():s.set_color(EDGE)
            ax.contourf(*curve,levels=[-np.inf,0],colors=['#fff6ee'],zorder=-2)
            ax.contour(*curve,levels=[0],linewidths=.8,colors=['#d58550'],zorder=-1)
            if not zoom:
                dots(ax,train,GRAY,.95,.22)
                dots(ax,held,ORANGE,1.5,.63 if j==0 else .35)
            if j==0:
                if zoom:dots(ax,held,ORANGE,2,.76)
                label=f'실측 중 군집 비중  {item.held/item.total:.1%}'
                color=MUTED
            elif j==1 and zoom:
                dots(ax,held,ORANGE,2,.55)
                dots(ax,two[inside],PURPLE,2,.46)
                label=f'생성 30,000행 중  {rec.two_inside:,}행'
                color=PURPLE
            elif not zoom and j in (1,2):
                arm,color=('one',BLUE) if j==1 else ('two',PURPLE)
                uv=np.load(base/f'{arm}_xy.npy')
                dots(ax,uv,color,1.1,.33)
                k=rec[arm+'_hit']
                label=f'원래 변수로 복원  {k:,}건  ({k/item.held:.1%})'
            else:
                mask=hit[('two_map' if j==2 else 'two') if zoom else 'only']
                if zoom:dots(ax,held[~mask],GRAY,2,.5)
                color=GREEN
                dots(ax,held[mask],color,3.5 if zoom else 6,.87)
                k=mask.sum()
                label=f'{k:,}건  ({k/item.held:.1%})'
            text(l+w/2,y-.002,label,11.3,color,True,'center')
    fig.add_artist(Line2D([.028,.972],[.065,.065],transform=fig.transFigure,color=EDGE,lw=.95))
    if zoom:
        foot='지도 기준은 같은 영역에 있는 합성 행이 가린 실측의 다섯 번째 이웃 거리 안에 들어온 경우다. 각 줄에서 같은 좌표를 같은 비율로 확대했다.'
    else:
        foot='주황색 선은 가린 군집의 경계다. 가운데 두 열에는 영역 안팎의 합성 행을 모두 그렸다. 마지막 열에서 초록색은 Type 1이 놓친 실제 사례다.'
    text(.028,.045,foot,11.6,MUTED)
    text(.028,.021,'복원은 원래 변수로 판정했다. 가린 실측의 다섯 번째 이웃 거리 안에 합성 행이 있고, 그 합성 행에 가까운 실측 15건 중 8건 이상이 가린 군집에 속해야 한다.',11.6,MUTED)
    return fig


if __name__=='__main__':
    for zoom,stem in [(False,'Masked_UMAP'),(True,'Coverage')]:
        with PdfPages(HERE/(stem+'.pdf')) as pdf:
            for n in NAMES:
                fig=page(n,zoom)
                pdf.savefig(fig,dpi=176)
                fig.savefig(OUT/(n+('_detail' if zoom else '')+'.png'),dpi=145)
                plt.close(fig)
