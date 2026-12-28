"""Render the original joint maps, a five-fold overview and one detail page per mask."""
from pathlib import Path
from matplotlib import use
use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import NullLocator
import os
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIG = ROOT/'figures'
CACHE = Path(os.environ['CHECK'])
RUN = Path(os.environ['RUN'])
NAMES = ['Credit','Adult','Shoppers']
COLS = {'Credit':(20,23),'Adult':(12,12),'Shoppers':(16,16)}
GRAY,ORANGE,BLUE,PURPLE,TEAL = '#8A99AA','#ED6915','#1379BC','#892DB0','#007A64'
INK,MUTED,RULE = '#132840','#465D76','#BBCAD9'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','text.color':INK,
                     'axes.edgecolor':RULE,'axes.linewidth':.85,'pdf.fonttype':3})

def axes(fig,box,limits):
    ax=fig.add_axes(box)
    ax.xaxis.set_major_locator(NullLocator())
    ax.yaxis.set_major_locator(NullLocator())
    ratio=fig.get_figwidth()*box[2]/(fig.get_figheight()*box[3])
    centre=(limits.min(axis=0)+limits.max(axis=0))/2
    dx=.544*max(np.ptp(limits[:,0]),ratio*np.ptp(limits[:,1]))
    ax.set_xlim(centre[0]-dx,centre[0]+dx)
    ax.set_ylim(centre[1]-dx/ratio,centre[1]+dx/ratio)
    return ax

def points(ax,xy,color,size,alpha,shape='o'):
    ax.scatter(*xy.T,c=color,marker=shape,s=size,lw=0,alpha=alpha,rasterized=True)

def legend(fig,y,items,fs=12.2):
    marks=[Line2D([],[],marker=m,ms=fs*.75,color=c,linestyle='None',markeredgewidth=0) for _,m,c in items]
    fig.legend(marks,[label for label,_,_ in items],loc='center',bbox_to_anchor=(.5,y),
               frameon=False,ncol=len(items),handletextpad=.25,columnspacing=1.7,fontsize=fs)

def text(f,x,y,value,size,bold=False,color=INK,align='left'):
    f.text(x,y,value,fontsize=size,ha=align,va='center',color=color,weight='bold' if bold else 'normal')

def save(fig,pdf,name=None):
    if name:
        fig.savefig(FIG/(name+'.png'),dpi=168)
    pdf.savefig(fig,dpi=153)
    plt.close(fig)

def four(row,pdf):
    n=row.dataset
    fig=plt.figure(figsize=(14.6,10.8))
    text(fig,.035,.962,f'{n}    /    학습에서 가린 집단과 합성 행 비교',21,True)
    text(fig,.035,.914,f'가린 집단     {row.group}     ·     주황색으로 표시한 {row.hidden:,}행은 학습에 사용하지 않았습니다.',12.6,color=MUTED)
    legend(fig,.865,[(f'학습 실측  {row.train:,}행','o',GRAY),(f'가린 실측  {row.hidden:,}행','^',ORANGE),
                     ('Type 1  10,000행','o',BLUE),('Type 2  10,000행','D',PURPLE)])
    for i,tag in enumerate(('cluster','all')):
        src=np.load(RUN/'maps'/f'{n}_{tag}.npz')
        r,a,b,mask=[src[k] for k in ['real','type1','type2','hidden']]
        assert len(r)==row.train+row.hidden and len(a)==len(b)==10000
        ref=np.load(os.environ['SRC']+'/'+n+'/labels1227.npy')
        np.testing.assert_array_equal(mask,ref==row.fold)
        left=.115+i*.432
        title=('군집 구성 변수' if not i else '전체 공통 변수')+f'  {COLS[n][i]}개'
        text(fig,left+.209,.818,title,15,True,align='center')
        for j in (0,1):
            ax=axes(fig,[left,.466-j*.337,.418,.32],np.vstack([r,a,b]))
            points(ax,r[~mask],GRAY,3.5,.47)
            points(ax,r[mask],ORANGE,7.5,.68,'^')
            if j:
                points(ax,a,BLUE,3.1,.46)
                points(ax,b,PURPLE,3.4,.42,'D')
    for j,label in enumerate(['전체 실측','전체 실측\n+ 합성 행']):
        text(fig,.056,.626-.337*j,label,13.5,True,align='center')
    text(fig,.5,.085,f'가린 실측 {row.hidden:,}건 중     Type 1 도달  {row.type1:,}건 ({row.type1_rate:.2%})      ·      Type 2 도달  {row.type2:,}건 ({row.type2_rate:.2%})      ·      Type 2만 도달  {row.type2_only:,}건',12.3,True,align='center')
    text(fig,.5,.04,'각 열의 위아래는 같은 좌표입니다. 도달 여부는 그림에서의 겹침과 별개로, 투영 전 군집 구성 변수에서 계산했습니다.',11.3,color=MUTED,align='center')
    save(fig,pdf,n+'_all')

def overview_pdf():
    with PdfPages(ROOT/'Masked_real_UMAP.pdf') as pdf:
        for row in pd.read_csv(ROOT/'results/examples.csv').itertuples():
            four(row,pdf)

def frame(n):
    data=np.load(CACHE/f'{n}_fixed.npz')
    real,labels,syn=data['real'],data['labels'],data['synth']
    assert syn.shape==(5,2,9000,2)
    limits=np.vstack([real,syn.reshape(-1,2)])
    table=pd.read_csv(ROOT/'results/folds.csv')
    return real,labels,syn,limits,table[table.dataset==n].sort_values('fold')

def comparison(ax,k,row,real,labels,syn,small):
    inside=labels==row.fold
    hidden=real[inside]
    assert len(hidden)==row.hidden
    points(ax,real[~inside],GRAY,1.45 if small else 2.8,.30 if small else .37)
    if k==3:
        hits=np.load(CACHE/f'{row.dataset}_{row.fold}_hits.npz')
        covered=hits['type2']
        assert covered.sum()==row.type2 and (covered&~hits['type1']).sum()==row.type2_only
        # Avoid always painting hits over misses in dense clusters.
        order=np.random.default_rng(1227).permutation(len(hidden))
        colors=np.where(covered[order],TEAL,ORANGE)
        points(ax,hidden[order],colors,3.1 if small else 5.4,.72)
        # The bar preserves the numerical coverage even for coincident projections.
        for start,width,color in [(0,covered.mean(),TEAL),(covered.mean(),1-covered.mean(),ORANGE)]:
            ax.add_patch(Rectangle((start,-.037),width,.026,transform=ax.transAxes,
                                   facecolor=color,lw=0,clip_on=False))
    else:
        points(ax,hidden,ORANGE,4.3 if small else 7.4,.63,'^')
        if k==1:points(ax,syn[row.fold,0],BLUE,1.7 if small else 3.2,.45)
        if k==2:points(ax,syn[row.fold,1],PURPLE,1.9 if small else 3.5,.50,'D')

def key(fig,y,fs):
    legend(fig,y,[('학습 실측','o',GRAY),('가린 실측','^',ORANGE),('Type 1 합성','o',BLUE),
                  ('Type 2 합성','D',PURPLE),('Type 2가 도달한 실측','o',TEAL)],fs)

def grid(n,pdf):
    r,lab,syn,limits,table=frame(n)
    fig=plt.figure(figsize=(16.6,17.8))
    text(fig,.032,.97,f'{n}    /    다섯 군집을 하나씩 가린 결과',24,True)
    text(fig,.032,.936,'한 줄마다 주황색 군집 전체를 제외하고 남은 네 군집으로 생성했습니다. 각 방식은 9,000행씩 비교했습니다.',13,color=MUTED)
    key(fig,.9,13.1)
    titles=['학습표에서 제외한 군집','Type 1을 겹친 결과','Type 2를 겹친 결과','Type 2가 도달한 실측']
    colors=[INK,BLUE,PURPLE,TEAL]
    for k,label in enumerate(titles):
        text(fig,.145+k*.237,.862,label,14.2,True,colors[k],'center')
    for i,row in enumerate(table.itertuples()):
        top=.835-.1537*i
        text(fig,.032,top,row.group+f'   ·   {row.hidden:,}건',13.1,True)
        for k,(tag,num) in enumerate([('Type 1',row.type1),('Type 2',row.type2)],1):
            label=f'{tag}    {num:,}건   ({num/row.hidden:.2%})'
            text(fig,.145+k*.237,top,label,11.9,True,colors[k],'center')
        text(fig,.856,top,f'도달 {row.type2:,}건   ·   그중 Type 2만 {row.type2_only:,}건',11.7,True,TEAL,'center')
        for k in range(4):
            ax=axes(fig,[.032+k*.237,top-.132,.226,.118],limits)
            comparison(ax,k,row,r,lab,syn,True)
    text(fig,.032,.057,'마지막 열의 막대는 가린 실측 중 Type 2가 도달한 비율(초록)과 놓친 비율(주황)입니다. ‘Type 2만’은 초록색 중 Type 1이 놓친 건수입니다.',12.1,True)
    text(fig,.032,.03,f'실측으로 군집을 나눴던 UMAP을 고정했습니다. 도달 여부는 군집 구성 변수 {COLS[n][0]}개로 계산하며, 지도에서 점이 겹쳐도 도달로 인정되지 않을 수 있습니다.',11.4,color=MUTED)
    save(fig,pdf,n+'_folds')

def detail(n,pdf):
    r,lab,syn,limits,table=frame(n)
    for row in table.itertuples():
        fig=plt.figure(figsize=(14.6,11.3))
        text(fig,.035,.955,n+'    /    '+row.group+' 군집을 가린 경우',20.7,True)
        text(fig,.035,.908,f'학습 실측  {row.train:,}건      ·      가린 실측  {row.hidden:,}건      ·      Type 1과 Type 2 각각 9,000행      ·      두 방식 모두 도달  {row.both:,}건      ·      Type 2만 도달  {row.type2_only:,}건',12.7,color=MUTED)
        key(fig,.86,12.5)
        # Clockwise from the top left: real mask, Type 1, actual hits, Type 2.
        captions=['가린 실측 전체',f'Type 1과 실측    ·    {row.type1:,}건 도달 ({row.type1_rate:.2%})',
                  f'Type 2와 실측    ·    {row.type2:,}건 도달 ({row.type2_rate:.2%})',
                  f'Type 2가 도달한 실측 {row.type2:,}건과 놓친 실측 {row.hidden-row.type2:,}건']
        for k,title in enumerate(captions):
            left=.036+.473*(k%2)
            top=.809-.33*(k//2)
            text(fig,left+.227,top,title,14.3,True,[INK,BLUE,PURPLE,TEAL][k],'center')
            ax=axes(fig,[left,top-.295,.454,.271],limits)
            comparison(ax,k,row,r,lab,syn,False)
        text(fig,.036,.14,'학습표에서 제안한 조건',12.1,True)
        for j,s in enumerate(row.condition.split(' / ')):
            text(fig,.225,.14-j*.031,s,11.6)
        text(fig,.036,.032,'네 칸의 좌표는 같습니다. 오른쪽 아래의 초록 점은 투영 전 변수에서 Type 2가 도달한 실측입니다. 막대는 가린 집단 중 도달(초록)과 미도달(주황) 비율입니다.',11,color=MUTED)
        save(fig,pdf)

if __name__=='__main__':
    if '--examples' in sys.argv or len(sys.argv)==1:overview_pdf()
    if '--folds' in sys.argv or len(sys.argv)==1:
        with PdfPages(ROOT/'Five_masks_UMAP.pdf') as pdf:
            for n in NAMES:grid(n,pdf)
    if '--detail' in sys.argv or len(sys.argv)==1:
        with PdfPages(ROOT/'Per_fold_UMAP.pdf') as pdf:
            for n in NAMES:detail(n,pdf)
