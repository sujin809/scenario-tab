"""Main figure. Both panels use the full published map. No Type 1 points."""
from matplotlib.colors import to_rgba
from plot_mask import (ROOT,HERE,NAMES,OUT,INK,MUTED,EDGE,GRAY,ORANGE,PURPLE,
                       plt,PdfPages,Line2D,window,boundary,dots,pd,np)

COLUMNS=('학습에서 가린 실제 군집','가린 실제 군집과 Type 2')
COLORS=[(GRAY,'학습에 쓴 나머지 네 군집'),(ORANGE,'가린 실제 군집'),(PURPLE,'Type 2 합성 30,000행')]


def label(fig,x,y,text,size=13,color=INK,weight='normal',ha='left'):
    fig.text(x,y,text,ha=ha,va='center',size=size,c=color,weight=weight)


def legend(fig,y):
    markers=[Line2D([],[],marker='o',ms=9,ls='',color=c) for c,_ in COLORS]
    fig.legend(markers,[text for _,text in COLORS],loc='center',bbox_to_anchor=(.5,y),
               ncol=3,fontsize=14,handlelength=.85,frameon=False,columnspacing=3.2,labelcolor=INK)


def render_pair(fig,layout,n,z,r):
    left,width,y=layout
    w,h=fig.get_size_inches()
    i=r.fold
    loc=ROOT/f'{n}_{i}'
    idx=np.load(loc/'indices.npz')
    a,b,c,d=window(n,None,False)
    ratio=(d-c)/(b-a)
    height=width*w*ratio/h
    curve=boundary(z['centers'],i,(a,b,c,d))
    real=z['real'][idx['train']]
    held=z['real'][idx['test']]
    two=np.load(loc/'two_xy.npy')
    assert len(held)==r.held and len(two)==30000
    is_inside=(((two[:,None]-z['centers'])**2).sum(axis=2).argmin(axis=1)==i)
    assert is_inside.sum()==r.two_inside
    # Plot every point. Interleave the two point sets to avoid hiding either one.
    mix=np.vstack((held,two))
    assert ((mix[:,0]>=a)&(mix[:,0]<=b)&(mix[:,1]>=c)&(mix[:,1]<=d)).all()
    order=np.random.default_rng(1227).permutation(len(mix))
    orange=order<len(held)
    rgba=np.where(orange[:,None],to_rgba(ORANGE,.81),to_rgba(PURPLE,.41))
    scale=(width*w/5.6)**2
    for j,x in enumerate(left):
        ax=fig.add_axes([x,y,width,height],xticks=[],yticks=[],xlim=(a,b),ylim=(c,d),facecolor='#fdfefe')
        for spine in ax.spines.values():spine.set_color(EDGE)
        ax.contourf(*curve,levels=[-np.inf,0],colors=['#fff8f0'],zorder=-2)
        ax.contour(*curve,levels=[0],colors=['#dc9157'],linewidths=.95,zorder=-1)
        dots(ax,real,GRAY,1.65*scale,.25)
        if j==0:
            dots(ax,held,ORANGE,2.6*scale,.74)
        else:
            ax.scatter(*mix[order].T,s=scale*np.where(orange,2.7,1.65),c=rgba,
                       edgecolors='none',lw=0,rasterized=True)


def dataset_page(n,z,df):
    fig=plt.figure(figsize=(15.2,20.6),facecolor='white')
    label(fig,.031,.969,f'{n}    /    가린 군집과 Type 2의 분포',26,INK,'bold')
    label(fig,.967,.966,'SHARED  UMAP',15,MUTED,'bold','right')
    label(fig,.031,.937,'각 줄에서 주황색 군집 전체를 학습에서 빼고 나머지 네 군집으로 생성했다. 두 열의 좌표와 표시 범위는 같다.',14,MUTED)
    legend(fig,.908)
    fig.add_artist(Line2D([.031,.97],[.887,.887],transform=fig.transFigure,color=INK,lw=1.1))
    left=[.2,.592]
    width=.377
    label(fig,.031,.868,'가린 군집의 대표 특징',14,INK,'bold')
    for x,t in zip(left,COLUMNS):label(fig,x+width/2,.868,t,15,INK,'bold','center')
    for r in df.itertuples():
        y=.693-r.fold*.162
        render_pair(fig,(left,width,y),n,z,r)
        label(fig,.031,y+.136,r.region,11.5,MUTED)
        label(fig,.031,y+.116,r.trait,12.4,INK,'bold')
        label(fig,.031,y+.096,f'가린 실측   {r.held:,}건',12,ORANGE,'bold')
        label(fig,.031,y+.067,'가린 영역 안의 Type 2',11.5,MUTED)
        label(fig,.031,y+.049,f'{r.two_inside:,}행   ({r.two_inside/30000:.1%})',14,PURPLE,'bold')
        label(fig,.031,y+.025,'지도에서 가까운 실측',11.5,MUTED)
        label(fig,.031,y+.008,f'{r.two_near:,}건   ({r.two_near/r.held:.1%})',14,INK,'bold')
    fig.add_artist(Line2D([.031,.97],[.035,.035],transform=fig.transFigure,color=EDGE,lw=1))
    label(fig,.031,.018,'가린 실측마다 같은 군집의 다섯 번째 이웃까지 거리를 쟀다. 그 거리 안에 같은 영역의 Type 2가 있으면 지도에서 가깝다고 셌다.',12,MUTED)
    return fig


def fold_page(n,z,r):
    fig=plt.figure(figsize=(16,8.7),facecolor='white')
    label(fig,.035,.936,f'{n}    /    {r.trait} 중심 군집을 가린 경우',24,INK,'bold')
    label(fig,.965,.937,'SHARED  UMAP',14,MUTED,'bold','right')
    legend(fig,.838)
    left=[.034,.507]
    width=.459
    for x,t in zip(left,COLUMNS):label(fig,x+width/2,.754,t,16,INK,'bold','center')
    render_pair(fig,(left,width,.23),n,z,r)
    label(fig,.034,.161,'가린 실제 군집',13,MUTED)
    label(fig,.034,.10,f'{r.held:,}건',20,ORANGE,'bold')
    label(fig,.29,.161,'가린 영역에 들어간 Type 2',13,MUTED)
    label(fig,.29,.10,f'{r.two_inside:,} / 30,000행   ({r.two_inside/30000:.1%})',19,PURPLE,'bold')
    label(fig,.638,.161,'지도에서 Type 2와 가까운 실측',13,MUTED)
    label(fig,.638,.10,f'{r.two_near:,} / {r.held:,}건   ({r.two_near/r.held:.1%})',19,INK,'bold')
    label(fig,.034,.035,'지도에서 가까운 실측은 같은 영역에 속한 Type 2가 가린 실측의 다섯 번째 군집 내 이웃 거리 안에 있는 경우다.',12,MUTED)
    return fig


if __name__=='__main__':
    data=pd.read_csv(HERE/'results/splits.csv').merge(pd.read_csv(HERE/'results/scores.csv'),
        on=['dataset','fold','trait','held'],validate='1:1')
    with PdfPages(HERE/'Type2_UMAP.pdf') as report, PdfPages(HERE/'Type2_by_group.pdf') as individual:
        for n in NAMES:
            z=np.load(ROOT/f'{n}_split.npz')
            df=data[data.dataset==n].sort_values('fold')
            fig=dataset_page(n,z,df)
            fig.savefig(OUT/f'{n}_Type2.png',dpi=145)
            report.savefig(fig,dpi=157)
            plt.close(fig)
            for r in df.itertuples():
                fig=fold_page(n,z,r)
                individual.savefig(fig,dpi=157)
                plt.close(fig)
            print(n,flush=True)
