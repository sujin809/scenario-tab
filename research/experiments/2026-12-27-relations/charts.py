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

from scipy.spatial import ConvexHull
import sys
VIOLET='#8C3DB8'
AZURE='#197CB5'
GREEN='#009779'
GOLD='#CB770C'
support=pd.read_csv(RES/'candidates.csv').query('selected').sort_values('rank')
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
        records=support.query('dataset==@n and fold==@g')
        rec=records.iloc[0]
        f=page('공유 UMAP    /    세 가설 혼합',n+'   |   '+b.group+'을 가린 경우' if b.group[-1:]=='단' else n+'   |   가린 집단  ·  '+b.group,
            '한 분할에 가설 세 개를 적용했다.   학습에서 0건인 가설 '+str((records.train_hits==0).sum())+'개   /   이미 관측된 가설 '+str((records.train_hits>0).sum())+'개   /   조건별 배정량은 학습표만으로 결정했다.')
        explain(f,.064,.796,AZURE,'o','실측 학습표 또는 Type 1')
        explain(f,.324,.796,VIOLET,'D','Type 2 · 세 가설 혼합')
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
                cloud(ax,z[g,2],VIOLET,'D',2.2,.38)
            else:
                cloud(ax,u[l==g],GREEN,'^',2.8,.34)
                if j==1:cloud(ax,z[g,1],VIOLET,'D',2.7,.35)
                else:cloud(ax,z[g,3],GOLD,'s',3.1,.41)
        txt(f,.50,.079,f'가린 실측  {b.held:,}행     ·     시드 101     ·     세 시나리오에서 배정한 행을 모두 표시했다.',11,SECOND,False,'center')
        save(f,n+'_shared_'+str(g+1),'실측으로 적합한 한 UMAP에서 모든 방법의 좌표를 공유한다. 점선은 가장 바깥 점을 이은 선이며 빈 곳도 포함한다. 직전 방식은 당시 첫 제안만 생성했다.')

def overview_maps(n):
    u,l,z,joint=read(n)
    f=page('공유 UMAP    /    다섯 집단',n+'   |   Type 1과 Type 2의 분포 비교',
        '위에서 아래로 서로 다른 한 집단을 통째로 가렸다. 보라색은 각 방식의 합성 집단이다. 맨 오른쪽에서 가린 실측과 겹치는지 확인할 수 있다.')
    for j,a in enumerate(['실측 학습표','직전 방식과 Type 1','이번 Type 2와 Type 1','이번 Type 2와 가린 실측']):
        txt(f,.300+.188*j,.8,a,12,NAVY,True,'center',limit=.176)
    for g,b in enumerate(split[split.dataset==n].itertuples()):
        records=support.query('dataset==@n and fold==@g')
        rec=records.iloc[0]
        y=.645-g*.143
        txt(f,.042,y+.095,b.group,12,NAVY,True,limit=.155)
        txt(f,.042,y+.045,f'가린 실측 {b.held:,}행\n학습에 없던 제안 {(records.train_hits==0).sum()} / 3개',11,VIOLET,limit=.155)
        for j in range(4):
            ax=view(f,[.211+.188*j,y,.177,.127],joint)
            if j==0:cloud(ax,u[l!=g],AZURE,size=.58,alpha=.35)
            elif j in [1,2]:
                cloud(ax,z[g,0],AZURE,size=1.3,alpha=.52)
                cloud(ax,z[g,2 if j==1 else 1],VIOLET,'D',1.3,.4)
            else:
                cloud(ax,u[l==g],GREEN,'^',1.35,.48)
                cloud(ax,z[g,1],VIOLET,'D',1.3,.42)
    save(f,n+'_overview','파랑은 실측 학습표 또는 Type 1, 보라는 해당 방식의 Type 2, 초록은 가린 실측이다. 한 지도와 같은 축을 사용했다. 생성 방법별로 첫 시드 3,000행을 모두 그렸다.')


if __name__=='__main__':
    import time
    for n in ['Credit','Shoppers','Adult']:
        for _ in range(600):
            if (OUT/n/'shared.npy').exists():break
            time.sleep(2)
        overview_maps(n)
        individual(n)
        print(n,flush=True)
