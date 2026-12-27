from pathlib import Path
import numpy as np, pandas as pd
import os,sys
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams['font.family']=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
plt.rcParams['pdf.fonttype']=3
F=Path(os.environ['F'])
navy='#102E46'; dim='#496279'; gold='#ED8A24'; teal='#00776F';blue='#194CB8'; grey='#A2B2C5'
style=['#A2538C','#45849E','#858440','#475B92',gold]
order=[4,3,0,1,2]
descs=['한도 25만 · 사용률 31%','청구 3개월 · 사용률 0.08%','전액 납부 4개월 · 사용률 2.6%','43세 · 사용률 72%','26세 · 사용률 69%']
U=np.load('scores/real_layout.npy');y=np.load('hidden/group.npy'); n=np.bincount(y)
geo=pd.read_csv('audit/geometry.csv')
def label(f,x,y,text,size=12,c=navy,b=True,ha='left'):
    return f.text(x,y,text,ha=ha,va='center',fontsize=size,fontweight='bold' if b else 'normal',color=c)
def dot(f,x,y,c,desc,size=10.7):
    f.add_artist(Line2D([x],[y],marker='o',lw=0,ms=8,color=c,transform=f.transFigure))
    label(f,x+.011,y,desc,size,c if c!=gold else '#AA5008')
def line(f,start,end,color='#CFDCE6',width=1):
    f.add_artist(Line2D([start[0],end[0]],[start[1],end[1]],lw=width,color=color,transform=f.transFigure))
def band(f,x,y,w,h,c):
    f.add_artist(Rectangle((x,y),w,h,facecolor=c,edgecolor='none',transform=f.transFigure,zorder=-1))
def scatter(ax,a,c,s=1.3,alpha=.55):
    ax.scatter(*a.T,edgecolors='none',c=c,s=s,alpha=alpha,rasterized=True)
def canvas():
    f=plt.figure(figsize=(16,8.45),facecolor='white')
    band(f,0,.986,1,.014,teal)
    return f
def page(j,covonly=False):
    g=y==j; h=U[g]
    colors=style.copy()
    colors[4],colors[j]=colors[j],colors[4]
    train=len(y)-n[j]
    f=canvas()
    projected=not covonly
    if projected:
        S=np.split(np.load(f'scores/fold{j}_projection.npy'),2)
        assert len(S[0])==10000
    label(f,.031,.933,('합성 행의 위치' if projected else '실제 고객 커버리지')+'    /    '+descs[j]+' 집단을 가린 경우',21.5)
    label(f,.032,.869,'실제 고객 30,000명 중 '+f'{train:,}명으로 학습했다. 주황색 집단 {n[j]:,}명은 평가에만 썼다. 집단 이름은 중앙값을 요약한 것이다.',12.4,dim,False)
    for x,i in zip([.039,.215,.391,.573,.775],order):
        dot(f,x,.804,colors[i],descs[i]+('  (가림)' if j==i else ''),10.8)
    line(f,(.03,.76),(.97,.76))
    title=['실제 5개 집단','학습에 사용한 4개 집단','Type 1   기존 분포 재현','Type 2   시나리오 적용']
    x0=[.027,.265,.503,.741];w=.226
    lim=np.array([[-8.2,19.6],[-9.2,16.8]])
    if projected:
        joint=np.vstack([U]+S)
        assert (joint.min(axis=0)>lim[:,0]).all() and (joint.max(axis=0)<lim[:,1]).all(),(joint.min(0),joint.max(0))
    for i,x in enumerate(x0):
        c=navy if i<=1 else blue if i==2 else teal
        label(f,x+w/2,.714,title[i],13.2,c,True,'center')
        ax=f.add_axes([x,.273,w,.402])
        ax.set_xlim(*lim[0]);ax.set_ylim(*lim[1]);ax.set_aspect('equal','box');ax.set_facecolor('#F6F8FB');ax.set_xticks([]);ax.set_yticks([])
        ax.spines[:].set_visible(False)
        if i<=1:
            for l in order:
                if l!=j:scatter(ax,U[y==l],colors[l],1.05,.46)
            if i==0:scatter(ax,h,gold,1.4,.65)
            if i==0:
                cap='전체 30,000명';sub=f'주황색 집단 {n[j]:,}명 포함'
            else:
                cap=f'학습 {train:,}명';sub='주황색 집단은 학습에서 전원 제외'
        else:
            saved=np.load(f'scores/fold{j}_type{i-1}.npz')
            hit=saved['hit']; inside=saved['inside']
            if projected:
                pts=S[i-2]
                scatter(ax,pts[~inside],grey,1.45,.38)
                scatter(ax,h,gold,1.55,.52)
                scatter(ax,pts[inside],c,4.5,.81)
                cap=f'합성 10,000행 중 {inside.sum():,}행'
                sub='가린 집단으로 분류된 합성 행'
            else:
                scatter(ax,U[~g],'#B5C4D2',1.05,.22)
                scatter(ax,h[~hit],gold,1.5,.58)
                scatter(ax,h[hit],c,3.0,.68)
                cap=f'{hit.sum():,}명  ({hit.mean():.2%})'
                sub=f'가린 고객 {len(h):,}명 중 커버된 인원'
        label(f,x+w/2,.230,cap,13.35,c,True,'center')
        label(f,x+w/2,.187,sub,10.8,dim,False,'center')
    line(f,(.03,.145),(.97,.145))
    if projected:
        label(f,.032,.099,'오른쪽 두 그림은 실제로 생성한 행을 표시한다. 주황색은 가린 실제 고객, 파란색과 초록색은 가린 집단에 배정된 합성 행, 회색은 나머지 합성 행이다.',11.15,navy)
    else:
        label(f,.032,.099,'오른쪽 두 그림의 점은 실제 고객이다. 파란색과 초록색은 가까운 합성 고객이 있는 경우, 주황색은 놓친 경우다. 회색은 학습에 사용한 네 집단이다.',11.15,navy)
    vals=geo[geo.group==j].groupby('arm').coverage.mean()
    label(f,.032,.048,f'UMAP은 첫 번째 반복을 보여 준다. 7개 특성으로 계산한 3회 평균 커버리지는 Type 1 {vals.type1:.2%}, Type 2 {vals.type2:.2%}다.',10.65,dim,False)
    return f
def overview():
    f=canvas()
    label(f,.031,.928,'학습표에서 실제 집단 하나를 통째로 제외한 다섯 번의 실험',22)
    label(f,.032,.861,'표의 한 줄이 한 번의 실험이다. 주황색 칸은 가린 집단에서 학습에 들어간 고객이 0명임을 뜻한다. 나머지 네 집단은 전원 학습에 들어갔다.',12.3,dim,False)
    headers=['가린 집단의 특징','26세\n사용률 69%','43세\n사용률 72%','한도 25만\n사용률 31%','청구 3개월\n사용률 0.08%','전액 납부\n4개월','학습 합계','평가 합계','Type 1\n커버리지','Type 2\n커버리지']
    widths=np.array([.193,.085,.085,.092,.096,.084,.084,.084,.084,.084])
    widths*=.94/widths.sum()
    coords=.03+np.r_[0,widths.cumsum()]
    band(f,.03,.707,.94,.102,navy)
    for col,s in enumerate(headers):
        label(f,(coords[col]+coords[col+1])/2,.757,s,11.15,'white',True,'center')
    for row,j in enumerate(order):
        vals=geo[geo.group==j].groupby('arm').coverage.mean()
        cells=[descs[j]]+['0' if i==j else f'{n[i]:,}' for i in order]+[f'{len(U)-n[j]:,}',f'{n[j]:,}',f'{vals.type1:.2%}',f'{vals.type2:.2%}']
        top=.701-row*.085
        band(f,.03,top-.081,.94,.081,'#F0F5FA' if row%2==0 else '#F9FBFD')
        band(f,coords[row+1],top-.081,widths[row+1],.081,'#FFE2BD')
        for col,s in enumerate(cells):
            c=navy if col<8 else blue if col==8 else teal
            if s=='0':c='#AA4405'
            label(f,coords[0]+.009 if not col else (coords[col]+coords[col+1])/2,top-.041,s,11.15 if not col else 12.1,c,col==0 or col>5 or s=='0','left' if not col else 'center')
    label(f,.031,.215,'고객 ID 30,000개 검증 완료    /    각 고객은 한 번만 평가에 포함됐고, 같은 실험에서 학습과 평가 양쪽에 들어간 고객은 0명이다.',12.2,teal)
    label(f,.031,.148,'커버리지 기준    가린 고객의 다섯 번째 실제 이웃 거리 안에 같은 집단으로 배정된 합성 고객이 한 명 이상 있을 때 그 고객을 한 번 센다.',11.1,navy)
    label(f,.031,.092,'평가자만 실제 표로 군집과 UMAP을 정했다. 합성 행은 생성이 끝난 후 같은 좌표계에 투영했다. 2차원에서 점이 겹치는 정도는 점수에 반영하지 않았다.',10.6,dim,False)
    label(f,.031,.048,'집단 이름은 중앙값을 요약했다. 한도는 대만달러 단위다. Type 2는 일부씩 납부하며 연체 기록 없이 높은 한도 사용률이 이어지는 행동을 강조했다.',10.6,dim,False)
    return f
def render(f,path):
    f.savefig(path,dpi=145)
    f.savefig('scores/'+path.stem+'_inspect.png',dpi=76)
    plt.close(f)
if __name__=='__main__':
    j=4
    render(overview(),F/'Credit_Cluster_Audit.png')
    render(page(j,True),F/'Credit_Cluster_Coverage.png')
    render(page(j),F/'Credit_Cluster_UMAP.png')
    if 'all' in sys.argv:
        with PdfPages(F/'Credit_Cluster_UMAP.pdf') as pdf:
            for q in [None]+[(i,c) for i in order for c in (False,True)]:
                f=overview() if q is None else page(*q)
                f.savefig('scores/'+('summary' if q is None else f'fold{q[0]}_{int(q[1])}')+'.png',dpi=123)
                pdf.savefig(f,dpi=148)
                plt.close(f)
