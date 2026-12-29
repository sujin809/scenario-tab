"""Identical train, held and Type 2 rows in both panels. No fit to labels."""
import sys
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from plot_mask import plt,PdfPages,INK,MUTED,EDGE,ORANGE,PURPLE,AXES
from type2_maps import label
from density import CACHE,read,score,NAMES,np,pd,OLD

GRAY='#738da6'
COLOR='#007160'


def legend(fig,y):
    keys=[(GRAY,'학습에 쓴 실측'),(ORANGE,'가린 실측'),(PURPLE,'Type 2 합성 30,000행')]
    fig.legend([Line2D([],[],marker='o',ms=9,ls='',color=c) for c,_ in keys],[s for _,s in keys],
               loc='center',bbox_to_anchor=(.5,y),ncol=3,fontsize=14,handlelength=.85,
               frameon=False,columnspacing=3,labelcolor=INK)


def points(ax,n,g,mode,width):
    train,hidden,synth=read(n,g,mode)
    x=np.vstack([train,hidden,synth])
    y=np.repeat(np.arange(3),[len(train),len(hidden),len(synth)])
    p=np.random.default_rng(1227).permutation(len(x))
    if mode=='fixed':
        b=AXES.loc[n]
        limits=(b.xmin,b.xmax,b.ymin,b.ymax)
    else:
        w,h=np.ptp(x,axis=0)
        a,b=(x.min(axis=0)+x.max(axis=0))/2
        r=max(w/1.78,h)*.54
        limits=(a-1.78*r,a+1.78*r,b-r,b+r)
    a,b,c,d=limits
    assert (x[:,0]>=a).all() and (x[:,0]<=b).all() and (x[:,1]>=c).all() and (x[:,1]<=d).all()
    ax.set(xlim=(a,b),ylim=(c,d),xticks=[],yticks=[],facecolor='#fdfefe')
    for s in ax.spines.values():
        s.set_color(EDGE)
    # Use exactly the same layer order and sizes in both views.
    color=np.array([to_rgba(GRAY,.48),to_rgba(ORANGE,.85),to_rgba(PURPLE,.39)])
    sizes=np.array([1.75,2.85,1.65])*(width/5.6)**2
    ax.scatter(*x[p].T,c=color[y[p]],s=sizes[y[p]],lw=0,edgecolors='none',rasterized=True)


def pair(fig,n,i,y,width,xs,caption=12):
    w,h=fig.get_size_inches()
    for x,kind in zip(xs,['fixed','joint']):
        ax=fig.add_axes([x,y,width,width*w/h/1.78])
        points(ax,n,i,kind,width*w)
        with np.load(CACHE/f'{n}_{i}_{kind}_metrics.npz') as d:
            m=float(d['mixing'])
        label(fig,x+width/2,y-.22/h,f'지도에서 학습 행과 합성 행의 이웃 혼합률   {m:.1%}',
              caption,MUTED,'normal','center')


def details(n,i):
    with np.load(CACHE/f'{n}_{i}_features_metrics.npz') as d:
        return float(d['mixing']),float(d['k30_p90_two'])


def example():
    n,i='Shoppers',3
    for k in ('fixed','joint'):
        score((n,i,k))
    m,sparse=details(n,i)
    close=int(np.load(CACHE/f'{n}_{i}_eligible.npy').sum())
    fig=plt.figure(figsize=(16,9),facecolor='white')
    label(fig,.034,.932,'Shoppers    /    신규 방문이 많은 군집을 가린 경우',24,INK,'bold')
    label(fig,.966,.925,'같은 행  ·  다른 UMAP',15,MUTED,'bold','right')
    legend(fig,.837)
    label(fig,.263,.758,'기존 지도에 새 합성 행을 투영',17,INK,'bold','center')
    label(fig,.737,.758,'실측과 새 합성 행으로 함께 적합',17,INK,'bold','center')
    pair(fig,n,i,.255,.458,[.034,.508],14)
    fig.add_artist(Line2D([.034,.966],[.18,.18],transform=fig.transFigure,color=EDGE))
    for x,name,value,c in [
        (.034,'원래 변수에서 이웃 혼합률',f'{m:.1%}',INK),
        (.34,'학습표에서 드문 영역에 생성',f'{sparse:.1%}',PURPLE),
        (.65,'가린 실측 복원에 기여한 합성 행',f'{close:,} / 30,000행  ({close/30000:.1%})',COLOR)]:
        label(fig,x,.136,name,13,MUTED)
        label(fig,x,.079,value,20,c,'bold')
    label(fig,.034,.024,'각 지도는 같은 실측과 합성 행을 모두 표시한다. 혼합률은 두 표에서 8,000행씩 뽑아 가장 가까운 30개 이웃 중 다른 표 출신이 차지하는 비율로 계산했다.',11,MUTED)
    fig.savefig('figures/Shoppers_example.png',dpi=155)
    fig.savefig('Shoppers_example.pdf',dpi=170)
    plt.close(fig)


def all_groups():
    meta=pd.read_csv(OLD/'splits.csv')
    with PdfPages('Compare_UMAP.pdf') as pdf:
        for n in NAMES:
            fig=plt.figure(figsize=(15.2,22),facecolor='white')
            label(fig,.029,.971,n+'    /    같은 합성 행을 다른 UMAP에 놓으면',25,INK,'bold')
            label(fig,.029,.94,'각 줄에서 뺀 군집과 Type 2 3만 행은 고정했다. 왼쪽은 기존 지도, 오른쪽은 해당 줄의 실측과 합성 행으로 다시 만든 지도다.',13,MUTED)
            legend(fig,.91)
            fig.add_artist(Line2D([.03,.97],[.89,.89],transform=fig.transFigure,color=INK))
            for x,txt in zip([.029,.389,.781],['가린 군집의 대표 특징','기존 지도에 합성 행 추가','실측과 합성 행을 함께 적합']):
                label(fig,x,.87,txt,14,INK,'bold','left' if x<.1 else 'center')
            for row in meta[meta.dataset==n].itertuples():
                i=row.fold
                y=.704-.161*i
                mix,sparse=details(n,i)
                close=int(np.load(CACHE/f'{n}_{i}_eligible.npy').sum())
                pair(fig,n,i,y,.377,[.2,.592])
                label(fig,.029,y+.126,row.trait,12.3,INK,'bold')
                label(fig,.029,y+.107,f'가린 실측  {row.held:,}건',11.5,ORANGE,'bold')
                label(fig,.029,y+.082,'원래 변수에서 이웃 혼합률',11.5,MUTED)
                label(fig,.029,y+.065,f'{mix:.1%}',13,INK,'bold')
                label(fig,.029,y+.042,'학습표에서 드문 합성 행',11.5,MUTED)
                label(fig,.029,y+.025,f'{sparse:.1%}',13,PURPLE,'bold')
                label(fig,.029,y+.003,f'복원에 기여한 합성 행  {close/30000:.1%}',11.2,COLOR,'bold')
            fig.add_artist(Line2D([.03,.97],[.038,.038],transform=fig.transFigure,color=EDGE))
            label(fig,.029,.023,'혼합률은 학습표와 합성표에서 같은 수를 뽑아 이웃 30개 중 서로 다른 표의 비율을 센 값이다. 왼쪽 수치는 투영 전 변수로 계산했다.',11.8,MUTED)
            pdf.savefig(fig,dpi=147)
            fig.savefig(f'figures/{n}.png',dpi=130)
            plt.close(fig)
            print(n,flush=True)


if __name__=='__main__':
    example()
    if '--example' not in sys.argv:
        all_groups()
