"""Shared axes within a map. Neither point selection nor training depends on the projection."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
import numpy as np
import pandas as pd
from spaces import HERE, OUTPUT, COUNT, REP, VIEWS, path

FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)
BLUE, VIOLET, GREEN = '#1977b2', '#9041b9', '#009478'
GRAY, NAVY, MUTED, EDGE = '#94a0ae', '#12253b', '#475e76', '#b3c4d4'
FONT = 'Noto Sans CJK JP'
SERIF = 'DejaVu Serif'
mpl.rcParams.update({'font.family': FONT, 'text.color': NAVY, 'axes.edgecolor': EDGE,
                     'axes.linewidth':.85, 'pdf.fonttype':3, 'axes.unicode_minus':False})
labels = pd.read_csv(HERE.parent/'2026-12-28-edges/results/groups.csv')
density = pd.read_csv(OUTPUT/'map_density.csv').query('k==30 and quantile==.9')
names = dict(behavior15='4~8월 상환 이력 15개', cluster20='군집 구성 변수 20개',
             raw20='9월 제외 원자료 20개', raw23='전체 공통 변수 23개',
             behavior6='직업·가구 등 6개',cluster12='군집 구성 변수 12개',raw12='전체 공통 변수 12개',
             behavior7='방문 행동 7개',cluster16='군집 구성 변수 16개',raw16='전체 공통 변수 16개')
def title(name):
    return labels.loc[(labels.dataset==name)&(labels.fold==REP[name]),'group'].item()

def axes(fig, box, x):
    ax=fig.add_axes(box)
    ax.set_xticks([])
    ax.set_yticks([])
    # Expand either dimension rather than changing the aspect or cropping outliers.
    ratio=fig.get_figwidth()*box[2]/(fig.get_figheight()*box[3])
    cx,cy=(x.max(0)+x.min(0))/2
    span=max(np.ptp(x[:,0]),np.ptp(x[:,1])*ratio)*.542
    ax.set(xlim=(cx-span,cx+span),ylim=(cy-span/ratio,cy+span/ratio))
    return ax

def scatter(ax,x,kind,s=2,alpha=.32,hull=False):
    color,marker={'r':(GRAY,'o'),'t':(BLUE,'o'),'a':(VIOLET,'D'),'b':(GREEN,'^')}[kind]
    if hull:
        v=x[ConvexHull(x).vertices]
        ax.fill(*v.T,color=color,alpha=.038,lw=0,zorder=0)
        ax.plot(*np.vstack([v,v[:1]]).T,color=color,alpha=.72,ls='-.',lw=1,zorder=1)
    ax.scatter(*x.T,s=s,alpha=alpha,marker=marker,color=color,lw=0,rasterized=True,zorder=2)

def legend(fig,y,entries,size=12,family=FONT):
    keys=[Line2D([],[],marker=m,markersize=size*.68,color=c,linestyle='None',markeredgewidth=0)
          for _,m,c in entries]
    fig.legend(keys,[t for t,_,_ in entries],bbox_to_anchor=(.5,y),loc='center',frameon=False,
               ncol=len(keys),prop={'family':family,'size':size},handletextpad=.25,columnspacing=1.85)
def save(fig,pdf,tag):
    fig.savefig(FIG/f'{tag}.png',dpi=175)
    pdf.savefig(fig,dpi=170)
    plt.close(fig)

def pair(name,pdf):
    x=np.load(path(name)/'train_only_joint.npy')
    r,t,a,b=np.split(x,[-20000,-10000,-5000])
    fig=plt.figure(figsize=(15,6.75))
    fig.text(.5,.925,f'{name}   ·   Shared UMAP',ha='center',family=SERIF,weight='bold',size=25)
    legend(fig,.843,[('Real Train / Type 1','o',BLUE),('Type 2-A','D',VIOLET),('Type 2-B','^',GREEN)],15,SERIF)
    for j,header in enumerate([f'Real Train   (n = {len(r):,})','Ours   (n = 20,000)']):
        left=.021+j*.487
        fig.text(left+.235,.76,header,ha='center',family=SERIF,weight='bold',size=18)
        ax=axes(fig,[left,.117,.47,.615],x)
        for sp in ax.spines.values():sp.set_edgecolor(NAVY)
        if j==0:scatter(ax,r,'t',2.9,.32,True)
        else:
            for v,k,s in [(t,'t',3.2),(a,'a',3.7),(b,'b',5.1)]:scatter(ax,v,k,s,.34,True)
    fig.text(.5,.062,f'{names[VIEWS[name][-1]]}   ·   {title(name)} 집단 제외   ·   Type 1  10,000행    /    Type 2-A, 2-B  각각 5,000행',
             size=11.7,ha='center',weight='bold')
    fig.text(.5,.022,'실제 학습 행과 합성 행을 함께 투영했다. 두 패널은 같은 좌표를 쓴다. 점선은 외곽점을 이은 선으로, 관측이 없는 빈 공간도 포함한다.',
             size=10.4,color=MUTED,ha='center')
    save(fig,pdf,name)

def views(name,pdf):
    tags=VIEWS[name]
    fig=plt.figure(figsize=(16 if name=='Credit' else 14,10.4))
    fig.text(.036,.942,f'{name}   /   같은 행을 다른 공간에 투영하면 Type 2의 위치가 얼마나 달라질까?',size=20,weight='bold')
    fig.text(.036,.899,f'{title(name)} 집단을 가린 경우    ·    전체 실측 {COUNT[name]:,}행과 합성 20,000행    ·    각 칸 왼쪽 위 숫자는 Type 1 저밀도 영역에 놓인 Type 2 비율',
             size=12,color=MUTED)
    legend(fig,.858,[('전체 실측','o',GRAY),('Type 1','o',BLUE),('Type 2-A','D',VIOLET),('Type 2-B','^',GREEN)])
    width=.863/len(tags)
    for j,tag in enumerate(tags):
        left=.118+j*width
        fig.text(left+(width-.009)/2,.805,names[tag],size=13.7,ha='center',weight='bold')
        for i,(mode,desc) in enumerate([('type1','Type 1만\n먼저 투영'),('real','전체 실측만\n먼저 투영'),('joint','실측과 합성\n공동 투영')]):
            bot=.557-.242*i
            if j==0:fig.text(.061,bot+.114,desc,size=13.3,va='center',ha='center',weight='bold')
            x=np.load(path(name)/f'{tag}-{mode}.npy')
            ax=axes(fig,[left,bot,width-.009,.23],x)
            real,t,a,b=np.split(x,[-20000,-10000,-5000])
            for v,k,s,alpha in [(real,'r',.7,.23),(t,'t',1.3,.43),(a,'a',1.45,.44),(b,'b',2,.46)]:
                scatter(ax,v,k,s,alpha)
            value=density.query('dataset==@name and view==@tag and fit==@mode').combined.item()
            ax.text(.022,.968,f'{value:.1%}',va='top',transform=ax.transAxes,weight='bold',size=12.6,
                    bbox=dict(facecolor='white',alpha=.83,pad=1.2,edgecolor='none'))
    fig.text(.035,.034,'각 지도에서 Type 1의 30번째 이웃까지 거리가 긴 상위 10%를 기준으로 삼았다. 지도가 달라지면 거리 기준도 달라진다. 가린 실측의 복원율은 별도로 측정했다.',
             color=MUTED,size=11)
    save(fig,pdf,name+'_views')

def covered(pdf):
    fig=plt.figure(figsize=(15,10.8))
    fig.text(.034,.942,'Type 1이 놓친 실제 사례 중 어느 곳을 추가로 복원했을까?',size=22,weight='bold')
    fig.text(.034,.901,'가린 실측에서 처음 Type 1 10,000행이 닿지 못한 사례를 기준으로, 합성 행을 각각 10,000행 더했을 때를 비교했다.',size=12.8,color=MUTED)
    legend(fig,.855,[('전체 실측','o','#bfc9d6'),('처음 놓친 실측','o',NAVY),('Type 1 추가로 복원','o',BLUE),('Type 2 추가로 복원','D',VIOLET)],12)
    for j,header in enumerate(['처음 놓친 실측','Type 1을 더 생성한 경우','Type 2-A와 2-B를 더한 경우']):
        fig.text(.244+j*.301,.8,header,size=14.4,weight='bold',ha='center')
    for i,name in enumerate(REP):
        x=np.load(path(name)/f'{VIEWS[name][1]}-joint.npy')
        r=x[:COUNT[name]]
        with np.load(path(name)/'held.npz') as z:
            hid=r[z['index']]
            miss,one,two=z['miss'],z['extra'],z['a']|z['b']
        bot=.559-.24*i
        fig.text(.054,bot+.109,name,size=14,weight='bold',va='center',ha='center',rotation=90)
        for j,(v,c) in enumerate([(miss,NAVY),(one,BLUE),(two,VIOLET)]):
            ax=axes(fig,[.099+j*.301,bot,.29,.219],x)
            scatter(ax,r,'r',1.45,.18)
            if j:ax.scatter(*hid[miss].T,s=1.8,color=NAVY,alpha=.18,lw=0,rasterized=True)
            ax.scatter(*hid[v].T,s=3.6 if j else 2.1,color=c,marker='D' if j==2 else 'o',alpha=.72 if j else .48,lw=0,rasterized=True)
            label=f'{v.sum():,}건' if not j else f'+{v.sum():,}건   ({v.sum()/miss.sum():.1%})'
            ax.text(.022,.965,label,transform=ax.transAxes,size=12.4,color=c,weight='bold',va='top',
                    bbox=dict(facecolor='white',alpha=.83,pad=1,edgecolor='none'))
    fig.text(.034,.04,'파랑과 보라는 추가로 복원한 실측 행의 위치다. 군집 구성 변수로 거리를 측정했고, 시나리오 조건의 일치는 요구하지 않았다. 가로 세 칸이 한 지도를 공유한다.',
             color=MUTED,size=11)
    save(fig,pdf,'coverage')

def gains(pdf):
    df=pd.read_csv(OUTPUT/'groups.csv')
    fig=plt.figure(figsize=(15,9.7))
    fig.text(.034,.942,'합성 행 10,000개를 더했을 때, 가린 실측에 얼마나 더 닿았을까?',size=22,weight='bold')
    fig.text(.034,.899,'첫 Type 1 표본이 놓친 실측 중 추가 표본이 포괄한 비율을 표시했다. 표의 숫자는 중복을 제외한 실측 건수다.',size=12.6,color=MUTED)
    legend(fig,.848,[('Type 1을 더 생성','o',BLUE),('Type 2-A와 2-B를 함께 생성','D',VIOLET)],12.8)
    left=.375
    w=.29
    base=.741
    delta=.041
    for xpos,label in [(.033,'데이터'),(.134,'가린 집단의 특징'),(.735,'처음 놓친 수'),(.81,'Type 1'),(.889,'Type 2'),(.97,'조건도 일치')]:
        fig.text(xpos,.794,label,size=11.8,weight='bold',ha='left' if xpos<left else 'right')
    for tick in range(0,61,20):
        xpos=left+w*tick/60
        fig.text(xpos,.794,f'{tick}%',size=10.6,color=MUTED,ha='center')
        fig.add_artist(Line2D([xpos,xpos],[.101,.778],color='#dce4ec',lw=.8,zorder=0))
    for idx,r in enumerate(df.itertuples()):
        j=idx//5
        y=base-idx*delta-j*.021
        if idx%5==0:
            fig.text(.033,y,r.dataset,size=13,weight='bold',va='center')
            fig.add_artist(Line2D([.032,.97],[y+.031,y+.031],color=EDGE,lw=1))
        fig.text(.134,y,r.group,size=11.1,va='center')
        a,b=left+w*np.array([r.extra_1,r.either])/r.missed/.6
        fig.add_artist(Line2D([a,b],[y,y],color='#acbbcb',lw=1.7))
        for xpos,c,m in [(a,BLUE,'o'),(b,VIOLET,'D')]:
            dy=(.005 if m=='o' else -.005) if abs(a-b)<.006 else 0
            fig.add_artist(Line2D([xpos],[y+dy],linestyle='none',marker=m,ms=7,mec='white',mew=.55,color=c))
        for xpos,value,c in [(.735,r.missed,NAVY),(.81,r.extra_1,BLUE),(.889,r.either,VIOLET),(.97,r.same_condition,NAVY)]:
            fig.text(xpos,y,f'{value:,}',size=12,color=c,weight='bold' if (r.either>r.extra_1 and c==VIOLET) else 'normal',va='center',ha='right')
    fig.add_artist(Line2D([.032,.97],[.097,.097],color=EDGE,lw=1))
    fig.text(.033,.055,'마지막 열은 Type 2로 추가 복원한 실측 중 해당 합성 행의 세 가지 생성 조건도 만족한 건수다. 같은 사람이 여러 조건에 해당해도 한 번만 셌다.',size=11.4,color=MUTED)
    save(fig,pdf,'groups')

if __name__=='__main__':
    with PdfPages(HERE/'Shared_UMAP.pdf') as pdf:
        for name in REP:pair(name,pdf)
        gains(pdf)
        covered(pdf)
        for name in REP:views(name,pdf)
