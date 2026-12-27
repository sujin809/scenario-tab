"""Rebuild the five UMAP pages from local evaluation coordinates. No row data published."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from fontTools.ttLib import TTFont
from functools import lru_cache
STUDY=Path(__file__).resolve().parent
OUT=Path(os.environ['OUT'])
FIG=STUDY/'figures'
RES=STUDY/'results'
NAMES=['Adult','Credit','Shoppers']
NAVY='#142840';SECOND='#476078';GRAY='#A4B5C5';LIGHT='#ECF2F6';TEAL='#00776F';ORANGE='#DB5A18';BLUE='#2459B0'
COLORS=['#1261B3','#CC6110','#098575','#945BB2','#BC355B']
split=pd.read_csv(RES/'splits.csv')
bench=pd.read_csv(RES/'benchmark.csv')
@lru_cache(None)
def font(bold=False):
    label='Bold' if bold else 'Regular'
    dst=OUT/f'kr{label}.otf'
    if not dst.exists():
        path=Path(os.environ.get('NOTO_DIR','/usr/share/fonts/opentype/noto'))/f'NotoSansCJK-{label}.ttc'
        TTFont(path,fontNumber=1).save(str(dst))
    return FontProperties(fname=str(dst))

def txt(f,x,y,s,size=13,c=NAVY,bold=False,ha='left',limit=None):
    t=f.text(x,y,str(s),fontproperties=font(bold),fontsize=size,color=c,ha=ha,va='center',linespacing=1.38)
    if limit is not None:
        width=t.get_window_extent(renderer=f.canvas.get_renderer()).width/f.bbox.width
        if width>limit:t.set_fontsize(size*limit/width)
    return t

def box(f,x,y,w,h,c):
    f.add_artist(Rectangle((x,y),w,h,transform=f.transFigure,facecolor=c,edgecolor='none',zorder=-10))

def page(section,title,subtitle):
    f=plt.figure(figsize=(16,11.3),dpi=90,facecolor='white')
    txt(f,.042,.963,'SJDS    /    '+section,12,TEAL,True)
    txt(f,.958,.963,'2026. 12. 27    ·    Adult   /   Credit   /   Shoppers',11,SECOND,ha='right')
    txt(f,.041,.907,title,26,NAVY,True,limit=.916)
    txt(f,.042,.860,subtitle,13,SECOND,limit=.916)
    box(f,.042,.831,.916,.002,NAVY)
    return f

def save(f,name,foot):
    box(f,.042,.055,.916,.0016,LIGHT)
    txt(f,.042,.031,foot,11,SECOND,limit=.916)
    f.savefig(FIG/(name+'.png'),dpi=150,facecolor='white')
    plt.close(f)

def panel(f,rect,u):
    ax=f.add_axes(rect)
    ax.set_facecolor('#F5F8FB')
    ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():s.set_visible(False)
    low=u.min(0);high=u.max(0);pad=(high-low)*.035
    ax.set_xlim(low[0]-pad[0],high[0]+pad[0])
    ax.set_ylim(low[1]-pad[1],high[1]+pad[1])
    ax.set_aspect('equal',adjustable='datalim')
    # Use explicit bounds, equal units without clipping.
    w,h=rect[2]*16,rect[3]*11.3
    center=(low+high)/2
    width=max((high-low+2*pad)/np.array([w,h]))
    ax.set_aspect('auto')
    ax.set_xlim(center[0]-width*w/2,center[0]+width*w/2)
    ax.set_ylim(center[1]-width*h/2,center[1]+width*h/2)
    return ax

def dots(ax,u,color,s,a):
    ax.scatter(u[:,0],u[:,1],s=s,c=color,alpha=a,linewidths=0,rasterized=True)

def baseline():
    f=page('실험 1    /    UMAP','기존 분포를 재현하면 실측 행과 어디에서 겹치는가?',
           '각 데이터셋의 실측 평가표와 같은 수의 Type 1 행을 함께 투영했다. 같은 행의 세 그림은 좌표를 공유한다.')
    for j,(title,c) in enumerate([('실측 평가표',ORANGE),('Ours · Adaptive DAG',BLUE),('두 표 겹쳐 보기',NAVY)]):
        txt(f,.302+.266*j,.80,title,14,c,True,'center')
    for i,n in enumerate(NAMES):
        u=np.load(OUT/n/'standard_map.npy')
        size=len(u)//2
        y=.588-i*.252
        txt(f,.042,y+.145,n,17,NAVY,True)
        txt(f,.042,y+.106,f'각 {size:,}행',12,SECOND)
        row=bench[(bench.dataset==n)&(bench.method=='Ours')].iloc[0]
        txt(f,.042,y+.05,f'Pair TVD  {row.pair:.4f}\nC2ST       {row.c2st:.4f}',11,SECOND)
        for j in range(3):
            ax=panel(f,[.172+.266*j,y,.254,.19],u)
            if j!=1:dots(ax,u[:size],ORANGE,3,.53)
            if j!=0:dots(ax,u[size:],BLUE,2.7,.50 if j==1 else .39)
    save(f,'Type1_UMAP','정답 열 제외  ·  UMAP 이웃 30, 최소 거리 0.12  ·  합성표 10,000행 중 실측과 같은 수를 고정 시드로 추출했다. 수치 지표에는 기존 평가 방식을 적용했다.')

def overview():
    f=page('실험 2    /    평가용 집단 구성','실측표에서 어떤 집단을 가렸나?',
           '정답을 제외하고 UMAP에서 가까운 행을 다섯 집단으로 묶었다. 각 집단의 특징은 분할을 끝낸 뒤 붙인 설명이다.')
    st=pd.read_csv(RES/'stability.csv').set_index('dataset')
    for i,n in enumerate(NAMES):
        x=.042+i*.31
        u=np.load(OUT/n/'layout.npy')
        y=np.load(OUT/n/'labels1227.npy')
        txt(f,x,.79,n+'    '+f'{len(y):,}행',17,NAVY,True)
        ax=panel(f,[x,.442,.29,.31],u)
        b=split[split.dataset==n]
        for j,row in enumerate(b.itertuples()):
            dots(ax,u[y==j],COLORS[j],2.2,.65)
            t=.401-j*.047
            box(f,x,t-.006,.008,.012,COLORS[j])
            txt(f,x+.015,t,row.group,12,limit=.216)
            txt(f,x+.29,t,f'{row.held:,}',12,SECOND,True,'right')
        box(f,x,.092,.29,.073,LIGHT)
        txt(f,x+.012,.143,'다른 투영 시드와의 집단 일치도',11,SECOND)
        txt(f,x+.012,.114,f'조정 랜드 지수  {st.loc[n,"ari"]:.3f}',13,TEAL,True)
    save(f,'Real_groups','시드 1227과 303을 비교했다. 조정 랜드 지수가 1에 가까울수록 두 분할이 유사하다. 집단별 설명·배정과 가린 행의 정보는 제안 및 생성에서 제외했다.')

from scipy.spatial import ConvexHull
import sys
VIOLET='#8C3DB8'
AZURE='#197CB5'
GREEN='#009779'
GOLD='#CB770C'
support=pd.read_csv(RES/'support.csv')
def cloud(ax,a,c,marker='o',size=3.2,alpha=.37,hull=False):
    if hull and len(np.unique(a,axis=0))>2 and np.linalg.matrix_rank(a-a.mean(axis=0))==2:
        outline=a[ConvexHull(a).vertices]
        ax.fill(outline[:,0],outline[:,1],facecolor=c,alpha=.055,linewidth=0)
        ax.plot(*np.vstack([outline,outline[:1]]).T,color=c,alpha=.67,lw=.85,ls='-.')
    ax.scatter(*a.T,c=c,s=size,marker=marker,alpha=alpha,linewidth=0,rasterized=True)

def view(f,coords,joint):
    ax=panel(f,coords,joint)
    ax.set_facecolor('#F9FBFD')
    for edge in ax.spines.values():
        edge.set_visible(True);edge.set_linewidth(.75);edge.set_color('#B4C4CD')
    return ax

def read(n):
    u=np.load(OUT/n/'layout.npy')
    labels=np.load(OUT/n/'labels1227.npy')
    xy=np.load(OUT/n/'shared.npy')
    return u,labels,xy,np.concatenate([u,xy.reshape(-1,2)])

def explain(f,x,y,c,marker,label):
    a=f.add_axes([x,y-.011,.015,.022]);a.set_axis_off()
    a.scatter([0],[0],s=88,c=c,marker=marker,linewidths=0)
    txt(f,x+.022,y,label,12,c,True)

def individual(n):
    u,l,z,joint=read(n)
    for g,b in enumerate(split[split.dataset==n].itertuples()):
        rec=support.query('dataset==@n and fold==@g and rank==1').iloc[0]
        f=page('공유 UMAP    /    사전 1순위',n+'   |   '+b.group+'을 가린 경우' if b.group[-1:]=='단' else n+'   |   가린 집단  ·  '+b.group,
            '제안한 집단    '+rec.scenario+'     /     학습표에서 '+f'{int(rec.train_hits):,}건'+',   별도 Type 1 표본 90,000행에서 '+f'{int(rec.reference_hits):,}건')
        explain(f,.064,.796,AZURE,'o','실측 학습표 또는 Type 1')
        explain(f,.324,.796,VIOLET,'D','Type 2 · 조건부 생성')
        explain(f,.562,.796,GREEN,'^','가려둔 실측')
        explain(f,.755,.796,GOLD,'s','같은 조건의 Type 1 재추출')
        a=view(f,[.042,.394,.449,.344],joint)
        b1=view(f,[.509,.394,.449,.344],joint)
        txt(f,.267,.758,f'실측 학습표   ·   {b.training:,}행',14,NAVY,True,'center')
        txt(f,.734,.758,'Type 1과 Type 2   ·   각각 3,000행',14,NAVY,True,'center')
        cloud(a,u[l!=g],AZURE,size=2.4,alpha=.26,hull=True)
        cloud(b1,z[g,0],AZURE,size=4.5,alpha=.47,hull=True)
        cloud(b1,z[g,1],VIOLET,'D',4.7,.37,True)
        for j,title in enumerate(['직전 방식  ·  Type 1과 겹쳐 보기','이번 Type 2와 가린 실측','같은 조건의 재추출과 가린 실측']):
            x=.042+j*.31
            txt(f,x+.148,.354,title,12.5,NAVY,True,'center',limit=.289)
            ax=view(f,[x,.105,.296,.226],joint)
            if j==0:
                cloud(ax,z[g,0],AZURE,size=2.1,alpha=.45)
                cloud(ax,z[g,4],VIOLET,'D',2.2,.38)
            else:
                cloud(ax,u[l==g],GREEN,'^',2.8,.34)
                if j==1:cloud(ax,z[g,1],VIOLET,'D',2.7,.35)
                else:cloud(ax,z[g,5],GOLD,'s',3.1,.41)
        txt(f,.50,.079,f'가린 실측  {b.held:,}행     ·     시드 101     ·     첫 제안의 조건을 적용한 행 전체를 표시했다.',11,SECOND,False,'center')
        save(f,n+'_shared_'+str(g+1),'실측으로 적합한 한 UMAP에서 모든 방법의 좌표를 공유한다. 점선은 가장 바깥 점을 이은 선이며 빈 곳도 포함한다. 직전 방식은 당시 첫 제안이다.')

def overview_maps(n):
    u,l,z,joint=read(n)
    f=page('공유 UMAP    /    다섯 집단',n+'   |   Type 1과 Type 2의 분포 비교',
        '위에서 아래로 서로 다른 한 집단을 통째로 가렸다. 보라색은 각 학습표에서 먼저 고른 가설이다. 맨 오른쪽에서 가린 실측과 겹치는지 확인할 수 있다.')
    for j,a in enumerate(['실측 학습표','직전 방식과 Type 1','이번 Type 2와 Type 1','이번 Type 2와 가린 실측']):
        txt(f,.300+.188*j,.8,a,12,NAVY,True,'center',limit=.176)
    for g,b in enumerate(split[split.dataset==n].itertuples()):
        rec=support.query('dataset==@n and fold==@g and rank==1').iloc[0]
        y=.645-g*.143
        txt(f,.042,y+.095,b.group,12,NAVY,True,limit=.155)
        txt(f,.042,y+.044,rec.scenario.replace(' · ','\n'),10,VIOLET,limit=.155)
        for j in range(4):
            ax=view(f,[.211+.188*j,y,.177,.127],joint)
            if j==0:cloud(ax,u[l!=g],AZURE,size=.58,alpha=.35)
            elif j in [1,2]:
                cloud(ax,z[g,0],AZURE,size=1.3,alpha=.52)
                cloud(ax,z[g,4 if j==1 else 1],VIOLET,'D',1.3,.4)
            else:
                cloud(ax,u[l==g],GREEN,'^',1.35,.48)
                cloud(ax,z[g,1],VIOLET,'D',1.3,.42)
    save(f,n+'_overview','파랑은 실측 학습표 또는 Type 1, 보라는 해당 방식의 Type 2, 초록은 가린 실측이다. 한 지도와 같은 축을 사용했다. 생성 방법별로 첫 시드 3,000행을 모두 그렸다.')

def foldmaps(n):
    f=page('실험 2    /    모든 분할과 가설',n+'   |   가린 집단과 합성 행이 겹치는 위치',
           '회색은 나머지 네 집단, 주황은 가린 실측 집단, 파란색은 Type 1, 청록색은 Type 2다. 각 칸 아래에 시나리오 조건과 세 번의 평균 커버리지를 적었다.')
    root=OUT/n
    u=np.load(root/'layout.npy')
    label=np.load(root/'labels1227.npy')
    gen=np.load(root/'shared.npy')[:,:4]
    joint=np.vstack([u,gen.reshape(-1,2)])
    w=.155
    for j,k in enumerate(['실측표','Type 1','Type 2 · 사전 1순위','Type 2 · 2순위','Type 2 · 3순위']):
        txt(f,.186+j*w+.074,.802,k,12.5,ORANGE if not j else (BLUE if j==1 else TEAL),True,'center')
    b=split[split.dataset==n]
    for g,row in enumerate(b.itertuples()):
        y=.675-g*.144
        name=row.group.replace('·기능직이 많은 기혼 집단','·기능직이\n많은 기혼 집단').replace('고용 형태·직종 미기재가 많은 집단','고용 형태·직종\n미기재가 많은 집단').replace('기혼 비중이 높고 직종이 다양한 집단','기혼 비중이 높고\n직종이 다양한 집단')
        txt(f,.042,y+.069,name,12,NAVY,True,limit=.138)
        txt(f,.042,y+.026,f'{row.held:,}행 제외',10.5,SECOND)
        a=stats[(stats.dataset==n)&(stats.fold==g)]
        for j in range(5):
            x=.186+j*w
            ax=panel(f,[x,y+.009,.148,.099],joint)
            dots(ax,u[label!=g],GRAY,.49,.26)
            dots(ax,u[label==g],ORANGE,1.8,.52)
            if j:
                c=BLUE if j==1 else TEAL
                dots(ax,gen[g,j-1],c,1.55,.51)
                arm='Type 1' if j==1 else 'Type 2'
                v=a[(a['rank']==max(1,j-1))&(a.arm==arm)].iloc[0]
                if j>1:
                    short=(v.scenario.replace(' 표시 다음 달에 ',' → ').replace(' 표시','').replace(' 집단에서 ',' · ')
                           .replace('상품 페이지 다수 열람 ','상품 ').replace('상품 페이지 소수 열람 ','상품 ')
                           .replace('계정 페이지 방문','계정 열람').replace('정보 페이지 방문','정보 열람')
                           .replace('종료율 상위 구간 ','종료율 ').replace('기혼·배우자 동거','기혼 동거')
                           .replace('근무','').replace('주 40시간','주 40h'))
                    txt(f,x+.074,y+.0005,short,9.4,SECOND,False,'center',limit=.144)
                txt(f,x+.074,y-.016,f'{v.coverage:.2%}',11,c,True,'center')
            else:txt(f,x+.074,y-.015,'가린 실측 집단',10,ORANGE,False,'center')
    save(f,n+'_all','실측 행으로 고정한 UMAP에 첫 반복의 합성표를 투영했다. 방법당 3,000행이다. 커버리지는 투영 전 특성에서 계산했다. 가설과 수치 비교는 같은 집단명으로 확인할 수 있다.')


if __name__=='__main__':
    if not sys.argv[1:]:
        baseline()
        overview()
    for n in sys.argv[1:] or NAMES:
        stats=pd.read_csv(RES/"means.csv")
        foldmaps(n)
        individual(n)
        overview_maps(n)
        print(n,flush=True)
