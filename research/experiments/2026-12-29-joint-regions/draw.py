"""Use original published viewport for all three panels."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'pdf.fonttype':3})
HERE = Path(__file__).resolve().parent
AXES = pd.read_csv(HERE.parent/'2026-12-28-shared-masks/results/axes.csv').set_index('dataset')
INK, MUTED, EDGE = '#122941', '#4b6379', '#cad7e1'
BLUE, PURPLE, GREEN = '#1270af', '#8834b1', '#007360'
COLOURS = ['#3567a0','#cb8040','#b33b69','#008782','#6650ae']
SUMMARY = {
    'Credit': '오른쪽 위 군집에 Type 2의 84.8%가 모였다. 그 군집의 실측 8,204명 중 6,959명은 이미 학습에 쓰였다.',
    'Adult': '두 유형 모두 아래쪽 가운데에 가장 많이 모였다. Type 2만 복원한 67명 중 63명은 오른쪽 가운데에 있다.',
    'Shoppers': 'Type 2는 아래쪽 가운데에 가장 많이 모였다. Type 2만 복원한 824건 중 577건은 위쪽 가운데에 있다.',
}


def boundaries(ax, km, order, x0, x1, y0, y1):
    # Voronoi boundaries clipped to the original viewport.
    gx,gy=np.meshgrid(np.linspace(x0,x1,600),np.linspace(y0,y1,360))
    centers=km.cluster_centers_[order].astype(float)
    dd=((np.stack((gx,gy),axis=-1)[:,:,None,:]-centers)**2).sum(axis=3)
    for k in range(5):
        ax.contour(gx,gy,dd[:,:,k]-np.min(np.delete(dd,k,axis=2),axis=2),
                   levels=[0],colors='#bccad7',linewidths=.6,zorder=0)


def plot(pdf, name, rows, data):
    real, a, b, km, order, held, _ = data
    bound = AXES.loc[name]
    x0,x1,y0,y1 = (bound[c] for c in ('xmin','xmax','ymin','ymax'))
    fig = plt.figure(figsize=(16,9.4),facecolor='white')
    def label(x,y,s,size=11,c=INK,w='normal',just='left'):
        fig.text(x,y,s,fontsize=size,c=c,weight=w,ha=just,va='center')
    def fill(x,y,width,height,c):
        fig.add_artist(Rectangle((x,y),width,height,transform=fig.transFigure,facecolor=c,lw=0,zorder=-1))
    label(.038,.946,name+'    /    같은 Shared UMAP에서 실측을 다섯 군집으로 나눈 결과',21,INK,'bold')
    label(.961,.946,'기존 표본 재분석    ·    유형별 10,000행',11,MUTED,'bold','right')
    label(.038,.895,SUMMARY[name],13,MUTED)
    labels=['전체 실측  '+f'{len(real):,}건','Type 1   ·   관측 시나리오','Type 2   ·   미관측 시나리오']
    for j,z in enumerate([real,a,b]):
        left=.038+j*.314
        colour=[INK,BLUE,PURPLE][j]
        label(left+.148,.835,labels[j],13,colour,'bold','center')
        ax=fig.add_axes([left,.519,.296,.296*16/9.4*(y1-y0)/(x1-x0)])
        ax.set(xticks=[],yticks=[],xlim=(x0,x1),ylim=(y0,y1))
        for edge in ax.spines.values():edge.set_edgecolor(EDGE)
        boundaries(ax, km, order, x0, x1, y0, y1)
        def points(v,c,s,alpha):
            ax.scatter(*v.T,s=s,c=c,lw=0,alpha=alpha,rasterized=True)
        if j:
            points(real,'#aab9c8',1.4,.20)
            points(z,colour,2.8,.51)
        else:
            for k,c in zip(order,COLOURS):
                points(real[km.labels_==k],c,2,.54)
        np.testing.assert_allclose(ax.get_xlim(),(x0,x1))
        np.testing.assert_allclose(ax.get_ylim(),(y0,y1))
    label(.038,.489,'경계선은 세 그림에서 같다. 가운데와 오른쪽의 회색은 전체 실측이다.',10,MUTED)
    label(.961,.489,'생성 비중은 각 유형의 합성 행 10,000건을 기준으로 계산했다.',10,MUTED,'normal','right')
    fill(.038,.395,.924,.056,'#edf3f8')
    cols=[.052,.206,.302,.395,.485,.637,.771,.854,.942]
    for i,title in enumerate(['그림 속 위치','실측 전체','학습에 사용','가린 실측','Type 1 생성 비중','Type 2 생성 비중','Type 1 복원','Type 2 복원','Type 2만 복원']):
        label(cols[i],.424,title,10.7,{4:BLUE,5:PURPLE,8:GREEN}.get(i,INK),'bold','left' if i in (0,4,5) else 'right')
    for k,r in enumerate(rows):
        yc=.367-k*.052
        fill(.038,yc-.026,.924,.0009,'#dbe3eb')
        fill(cols[0],yc-.009,.006,.018,COLOURS[k])
        label(cols[0]+.012,yc,r['region'],11,INK,'bold')
        for i,attr in [(1,'real'),(2,'used_in_training'),(3,'held'),(6,'reached_by_type1'),(7,'reached_by_type2'),(8,'reached_only_by_type2')]:
            label(cols[i],yc,f'{r[attr]:,}',11,GREEN if i==8 else INK,'bold' if i==8 else 'normal','right')
        for i,col,v in [(4,BLUE,r['generated_type1']),(5,PURPLE,r['generated_type2'])]:
            start=cols[i]-.041
            fraction=v/10000
            fill(start,yc-.005,.078,.010,'#e4edf5')
            fill(start,yc-.005,.078*fraction,.010,col)
            label(start+.123,yc,f'{fraction:.2%}',11,col,'bold','right')
    label(.038,.081,'복원 수는 원래 실험에서 학습에 쓰지 않은 실측만 대상으로 원래 변수에서 판정했다. 마지막 열은 그중 Type 1이 놓치고 Type 2가 복원한 실측이다.',11,INK,'bold')
    label(.038,.041,'생성 후에 실측을 다시 나눴으므로 각 군집에는 학습 행과 가린 행이 모두 있다. 새로운 군집 전체를 가리고 생성하는 실험은 별도로 필요하다.',10.4,MUTED)
    fig.savefig(HERE/'figures'/f'{name}.png',dpi=160)
    pdf.savefig(fig,dpi=160)
    plt.close(fig)


def overview(panels):
    fig=plt.figure(figsize=(17,15.4),facecolor='white')
    def text(x,y,s,size=12,c=INK,w='normal',a='left'):
        fig.text(x,y,s,fontsize=size,color=c,weight=w,ha=a,va='center')
    text(.027,.953,'Shared UMAP    /    Type 2가 모인 곳과 Type 2만 복원한 실측의 위치',22,INK,'bold')
    text(.027,.906,'각 열은 기존 좌표를 고정했다. 다섯 군집의 경계는 전체 실측으로 정했다.',12,MUTED)
    text(.974,.952,'기존 대표 분할    ·    유형별 10,000행',11,MUTED,'bold','right')
    for x,word,c in [(.592,'●  전체 실측',MUTED),(.675,'●  Type 1',BLUE),(.742,'●  Type 2',PURPLE),
                     (.808,'●  가린 실측','#c95509'),(.89,'●  Type 2만 복원',GREEN)]:
        text(x,.905,word,10.3,c,'bold')
    w=.303
    for j,(name,(rows,data)) in enumerate(panels.items()):
        real, a, b, km, order, held, only = data
        x=.027+.321*j
        bnd=AXES.loc[name]
        x0,x1,y0,y1=(bnd[key] for key in ('xmin','xmax','ymin','ymax'))
        text(x+w/2,.849,name,17,INK,'bold','center')
        h=w*17/15.4*(y1-y0)/(x1-x0)
        for i,low in enumerate([.637,.399,.161]):
            ax=fig.add_axes([x,low,w,h])
            ax.set(xticks=[],yticks=[],xlim=(x0,x1),ylim=(y0,y1))
            for edge in ax.spines.values(): edge.set_edgecolor(EDGE)
            boundaries(ax,km,order,x0,x1,y0,y1)
            def dots(v,col,s,alpha):
                ax.scatter(*v.T,s=s,c=col,lw=0,alpha=alpha,rasterized=True)
            if i==0:
                dots(real[~held],'#90a2b4',2,.38)
                dots(real[held],'#f06914',3,.62)
                caption=f'기존 실험에서 가린 실측   {held.sum():,}건'
            elif i==1:
                dots(real,'#bdc9d4',1.4,.18)
                dots(a,BLUE,2.6,.48)
                dots(b,PURPLE,2.6,.48)
                caption='같은 학습표로 생성한 Type 1과 Type 2'
            else:
                dots(real,'#9bafc0',1.7,.30)
                dots(real[held][only],GREEN,7,.85)
                caption=f'가린 실측 중 Type 2만 복원한 실측   {only.sum():,}건'
            text(x+w/2,low-.018,caption,11.8,[INK,INK,GREEN][i],'bold','center')
    text(.027,.079,'가운데 줄의 보라색은 합성 행이다. 아래 초록색은 원래 변수에서 Type 2가 가까이 도달했고 Type 1이 놓친 실제 행이다.',12,INK,'bold')
    text(.027,.043,'경계선은 생성이 끝난 뒤 위치를 비교하기 위해 그었다. 이 선으로 나뉜 다섯 군집을 새로 가리고 학습한 결과로 해석할 수 없다.',11,MUTED)
    fig.savefig(HERE/'figures/Overview.png',dpi=150)
    fig.savefig(HERE/'Locations.pdf',dpi=160)
    plt.close(fig)


def traits(panels):
    frame=pd.read_csv(HERE/'results/features.csv').query('layout=="joint"')
    fig=plt.figure(figsize=(16,13),facecolor='white')
    def text(x,y,s,size=12,c=INK,w='normal',a='left'):
        fig.text(x,y,s,fontsize=size,color=c,weight=w,ha=a,va='center')
    def fill(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,facecolor=c,lw=0,zorder=-1))
    text(.034,.956,'다섯 군집에 속한 실제 행은 어떤 특징을 공유할까?',23,INK,'bold')
    text(.966,.958,'Shared UMAP    /    전체 실측 기준',12,MUTED,'bold','right')
    text(.034,.917,'그림과 표의 색은 서로 대응한다. 두 조건 이상을 적은 경우 모두 만족한 행의 비율을 표시했다.',13,MUTED)
    for j,(name,(_,data)) in enumerate(panels.items()):
        real, _, _, km, order, _, _ = data
        q=frame[frame.dataset==name]
        bnd=AXES.loc[name]
        x0,x1,y0,y1=(bnd[key] for key in ('xmin','xmax','ymin','ymax'))
        y=.866-.264*j
        text(.034,y,name,17,INK,'bold')
        text(.338,y,f'실측 {len(real):,}건',11,MUTED,'normal','right')
        w=.304
        h=w*16/13*(y1-y0)/(x1-x0)
        ax=fig.add_axes([.034,y-.022-h,w,h])
        ax.set(xticks=[],yticks=[],xlim=(x0,x1),ylim=(y0,y1))
        for e in ax.spines.values(): e.set_edgecolor(EDGE)
        boundaries(ax,km,order,x0,x1,y0,y1)
        for k,col in zip(order,COLOURS):
            z=real[km.labels_==k]
            ax.scatter(*z.T,c=col,s=2.1,lw=0,alpha=.59,rasterized=True)
        fill(.365,y-.028,.601,.046,'#edf3f8')
        xs=[.38,.49,.764,.854,.952]
        for k,title in enumerate(['위치','자주 나타나는 특징','해당 건수 / 군집 전체','군집 내 비율','전체 표 비율']):
            text(xs[k],y-.004,title,11,INK,'bold','left' if k<2 else 'right')
        for i,r in enumerate(q.itertuples()):
            hrow=y-.048-i*.041
            fill(.365,hrow-.020,.601,.0009,'#dbe3eb')
            fill(xs[0],hrow-.007,.006,.014,COLOURS[i])
            text(xs[0]+.012,hrow,r.region,11,INK,'bold')
            text(xs[1],hrow,r.common_feature,11.1)
            text(xs[2],hrow,f'{r.group_matches:,} / {r.group_size:,}',11,MUTED,'normal','right')
            text(xs[3],hrow,f'{r.group_pct:.2f}%',12,GREEN,'bold','right')
            text(xs[4],hrow,f'{r.all_pct:.2f}%',11,MUTED,'normal','right')
    text(.034,.073,'Credit에서 잦거나 반복됐다는 표현은 4~8월 5개월 중 3개월 이상 해당했다는 뜻이다. 운영체제와 브라우저의 숫자는 원자료의 분류 코드다.',11,INK,'bold')
    text(.034,.043,'각 특징은 군집을 나눈 뒤 실제 행을 살펴보고 붙인 설명이다. 같은 특징이 다른 군집에도 있을 수 있다. 가린 군집을 포함한 전체 실측을 사용했다.',11,MUTED)
    fig.savefig(HERE/'figures/Features.png',dpi=165)
    fig.savefig(HERE/'Profiles.pdf',dpi=165)
    plt.close(fig)
