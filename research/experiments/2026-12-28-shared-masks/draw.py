"""One established viewport per dataset for every mask and every overlay."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from bounds import NAMES, DEST, ROOT, limits
from plot import plt, PdfPages, legend, dots, navy, gray, blue, purple, muted, serif
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

PRIOR=ROOT.parent/'2026-12-28-observed'/'results'
CHECK=Path(os.environ['CHECK'])
EXAMPLE=pd.read_csv(PRIOR/'examples.csv').set_index('dataset')
FOLDS=pd.read_csv(PRIOR/'folds.csv')
FIG=ROOT/'figures'
ORANGE='#e7620d'
GREEN='#008365'
RULE='#b2c1cf'
GROUPS=['#235aa7','#e19308','#b83d69','#008678','#7452b3']
RATIO=(15.6*.47)/(7.24*.568)

def txt(fig,x,y,s,pt,bold=False,col=navy,align='left',**kw):
    fig.text(x,y,s,fontsize=pt,weight='bold' if bold else 'regular',color=col,va='center',ha=align,**kw)

def area(fig,center,mid,w,box,edge=RULE):
    h=w*fig.get_figwidth()/fig.get_figheight()/RATIO
    ax=fig.add_axes([center-.5*w,mid-.5*h,w,h])
    ax.set(xticks=[],yticks=[],xlim=box[0],ylim=box[1])
    for spine in ax.spines.values():spine.set_edgecolor(edge)
    np.testing.assert_array_equal(np.array([ax.get_xlim(),ax.get_ylim()]),box)
    return ax

def save(fig,pdf,name=None):
    if name:fig.savefig(FIG/(name+'.png'),dpi=174)
    pdf.savefig(fig,dpi=161 if name else 120)
    plt.close(fig)

def overlay(ax,data,color,marker='o',size=3.6,alpha=.5):
    ax.scatter(*data.T,color=color,marker=marker,lw=0,s=size,alpha=alpha,rasterized=True)

def read(n):
    with np.load(DEST/f'{n}.npz') as src:
        z={k:src[k] for k in src}
    return z,limits(z),FOLDS[FOLDS.dataset==n].sort_values('fold')

def main(n,pdf):
    z,box,_=read(n)
    row=EXAMPLE.loc[n]
    is_out=z['labels']==row.fold
    t,h=z['real'][~is_out],z['real'][is_out]
    a,b=z['base1'],z['base2']
    assert (len(t),len(h),len(a),len(b))==(row.train,row.hidden,10000,10000)
    fig=plt.figure(figsize=(15.6,7.24))
    txt(fig,.5,.946,n+'   ·   Shared UMAP',25,True,align='center',family=serif)
    legend(fig,.842,[('학습 실측','o',gray),('가린 실측','^',ORANGE),('Type 1','o',blue),('Type 2','D',purple)],14)
    for i,title in enumerate([f'학습 실측 {row.train:,}건과 가린 군집 {row.hidden:,}건', '가린 군집과 합성 행 20,000건']):
        center=.021+.488*i+.235
        txt(fig,center,.783,title,16.3,True,align='center')
        ax=area(fig,center,.46,.47,box,navy)
        if i==0:
            dots(ax,t,gray,size=3.1,alpha=.38,hull=True)
            overlay(ax,h,ORANGE,'^',6.6,.65)
        else:
            dots(ax,a,blue,size=3.4,hull=True)
            dots(ax,b,purple,'D',3.6,.35,True)
            # Hollow markers keep synthetic points visible inside the hidden group.
            ax.scatter(*h.T,s=9,marker='^',facecolors='none',edgecolors=ORANGE,
                       linewidths=.48,alpha=.48,zorder=3,rasterized=True)
    txt(fig,.5,.124,f'가린 군집    {row.group}       /       Type 1 도달  {row.type1:,}건 ({row.type1_rate:.2%})       /       Type 2 도달  {row.type2:,}건 ({row.type2_rate:.2%})',12.2,True,align='center')
    txt(fig,.5,.072,f'Type 2만 도달한 실측은 {row.type2_only:,}건입니다. 두 유형은 각각 10,000행이며, 오른쪽의 주황색 세모는 왼쪽과 같은 실측입니다.',11.2,col=muted,align='center')
    txt(fig,.5,.029,'기존 Shared UMAP의 점 위치와 축을 고정했습니다. 점선은 빈 곳을 포함하는 외곽선이며, 도달 여부는 투영 전 특성에서 판정했습니다.',10.9,col=muted,align='center')
    save(fig,pdf,n+'_overlay')

def map_key(fig,y,fs):
    legend(fig,y,[('학습 실측','o',gray),('가린 실측','^',ORANGE),('Type 1','o',blue),
                  ('Type 2','D',purple),('Type 2가 도달한 실측','o',GREEN)],fs)

def panel(ax,k,z,row,small):
    g=int(row.fold)
    hidden=z['labels']==g
    train=z['real'][~hidden]
    targets=z['real'][hidden]
    assert (len(train),len(targets))==(row.train,row.hidden)
    overlay(ax,train,gray,size=1.2 if small else 2.6,alpha=.28 if small else .3)
    if k==3:
        hits=CHECK/f'{row.dataset}_{g}_hits.npz' if row.per_type==9000 else DEST/f'{row.dataset}_hits.npz'
        with np.load(hits) as m:
            one,two=m['type1'],m['type2']
        assert (one.sum(),two.sum(),(two&~one).sum())==(row.type1,row.type2,row.type2_only)
        rng=np.random.default_rng(1227)
        idx=rng.permutation(len(two))
        overlay(ax,targets[idx],np.where(two[idx],GREEN,ORANGE),size=3 if small else 5.3,alpha=.72)
        for start,w,c in [(0,two.mean(),GREEN),(two.mean(),1-two.mean(),ORANGE)]:
            ax.add_patch(Rectangle((start,-.035),w,.025,transform=ax.transAxes,
                                   facecolor=c,clip_on=False,lw=0))
    else:
        overlay(ax,targets,ORANGE,'^',3.7 if small else 6.3,.64)
        if k:
            data=z['synth'][g,k-1] if row.per_type==9000 else z[f'base{k}']
            assert len(data)==row.per_type
            overlay(ax,data,blue if k==1 else purple,'o' if k==1 else 'D',
                    1.95 if small else 3.6,.51 if k==1 else .46)

def grid(n,pdf):
    z,box,rows=read(n)
    fig=plt.figure(figsize=(17.4,17.2))
    txt(fig,.026,.963,n+'    /    같은 Shared UMAP에서 군집을 하나씩 가린 결과',22.5,True)
    txt(fig,.026,.919,'각 줄은 나머지 네 군집만으로 생성한 결과입니다. 모든 칸의 좌표가 같고, 두 유형은 분할마다 9,000행씩 비교했습니다.',13,col=muted)
    map_key(fig,.872,13.2)
    titles=['가린 군집의 위치','Type 1을 겹친 결과','Type 2를 겹친 결과','Type 2의 도달 여부']
    colors=[navy,blue,purple,GREEN]
    for k,s in enumerate(titles):txt(fig,.14+.24*k,.829,s,14.5,True,colors[k],'center')
    for i,row in enumerate(rows.itertuples()):
        y=.794-.151*i
        captions=[f'{row.group}   ·   {row.hidden:,}건',f'{row.type1:,}건 도달  ({row.type1_rate:.2%})',
                  f'{row.type2:,}건 도달  ({row.type2_rate:.2%})',
                  f'Type 2만 도달  {row.type2_only:,}건   ·   두 유형 모두  {row.both:,}건']
        for k,label in enumerate(captions):
            center=.14+.24*k
            txt(fig,center,y,label,11.6 if k==0 else 12.1,True,colors[k],'center')
            ax=area(fig,center,y-.071,.215,box)
            panel(ax,k,z,row,True)
    txt(fig,.026,.033,'마지막 열의 초록색은 Type 2가 도달한 실측, 주황색은 놓친 실측입니다. 아래 막대는 그 비중을 나타냅니다. 판정에는 투영 전 군집 구성 변수를 사용했습니다.',11.8,col=muted)
    save(fig,pdf,n+'_folds')

def detail(n,pdf,representative=False):
    z,box,rows=read(n)
    if representative:rows=EXAMPLE.reset_index().query("dataset==@n")
    for row in rows.itertuples():
        fig=plt.figure(figsize=(15.6,11.6))
        txt(fig,.032,.956,n+'    /    '+row.group+' 군집을 가린 경우',21,True)
        txt(fig,.032,.913,f'학습 실측 {row.train:,}건     ·     가린 실측 {row.hidden:,}건     ·     Type 1과 Type 2 각각 {row.per_type:,}행     ·     두 유형 모두 도달 {row.both:,}건     ·     Type 2만 도달 {row.type2_only:,}건',12.6,col=muted)
        map_key(fig,.864,12.5)
        captions=['학습에 쓰지 않은 실측의 위치',f'Type 1    /    {row.type1:,}건 도달 ({row.type1_rate:.2%})',
                  f'Type 2    /    {row.type2:,}건 도달 ({row.type2_rate:.2%})',
                  f'Type 2 도달 {row.type2:,}건과 미도달 {row.hidden-row.type2:,}건']
        for k,title in enumerate(captions):
            cx=.259+.482*(k%2)
            mid=.635-.376*(k//2)
            txt(fig,cx,mid+.186,title,14.2,True,[navy,blue,purple,GREEN][k],'center')
            panel(area(fig,cx,mid,.445,box),k,z,row,False)
        txt(fig,.032,.065,'기존 Shared UMAP 좌표를 유지했습니다. 오른쪽 아래에서 초록색은 Type 2가 도달한 가린 실측입니다. 도달 여부는 투영 전 특성에서 판정했습니다.',11.5,True)
        txt(fig,.032,.028,'학습에 쓴 실측은 회색, 가린 실측은 주황색입니다. 다른 분할의 행도 같은 지도에 투영했으며, 각 분할에서 생성기는 나머지 네 군집만 사용했습니다.',10.8,col=muted)
        save(fig,pdf,n+"_reference" if representative else None)

def atlas(n,pdf):
    z,box,rows=read(n)
    fig=plt.figure(figsize=(16.2,7.8))
    txt(fig,.032,.928,n+'    /    Shared UMAP에서 본 다섯 군집',23,True)
    txt(fig,.032,.857,'왼쪽은 실측 전체의 군집 소속입니다. 오른쪽은 해당 군집 전체를 학습에서 가렸을 때 각 유형이 도달한 비율입니다.',13.2,col=muted)
    ax=area(fig,.29,.501,.518,box,navy)
    order=np.random.default_rng(1227).permutation(len(z['real']))
    overlay(ax,z['real'][order],np.array(GROUPS)[z['labels'][order]],size=4.7,alpha=.6)
    for x,h in [(.595,'가린 군집'),(.80,'실측 수'),(.869,'Type 1'),(.943,'Type 2')]:
        txt(fig,x,.774,h,12.4,True,align='left' if x<.7 else 'center')
    for i,row in enumerate(rows.itertuples()):
        y=.698-i*.1115
        fig.add_artist(Line2D([.571,.975],[y+.051]*2,transform=fig.transFigure,color='#d6dfe9',lw=.84))
        fig.add_artist(Line2D([.58],[y],transform=fig.transFigure,linestyle='',marker='o',
                              markeredgewidth=0,ms=10,markerfacecolor=GROUPS[row.fold]))
        label=row.group
        if len(label)>13:
            j=min([k for k,c in enumerate(label) if c==' '],key=lambda k:abs(k-len(label)/2))
            label=label[:j]+'\n'+label[j+1:]
        txt(fig,.595,y,label,11.4,True,linespacing=1.35)
        txt(fig,.8,y,f'{row.hidden:,}',11.9,align='center')
        txt(fig,.869,y,f'{row.type1_rate:.2%}',12.1,True,blue,'center')
        txt(fig,.943,y,f'{row.type2_rate:.2%}',12.1,True,purple,'center')
    txt(fig,.032,.123,'같은 실측의 위치와 축을 모든 그림에서 유지했습니다. 각 군집을 가릴 때마다 나머지 네 군집으로 Type 1과 Type 2를 9,000행씩 생성했습니다.',12.1,True)
    txt(fig,.032,.063,'색은 기존 군집 소속을 뜻합니다. 군집을 나눌 때와 표시할 때 사용한 좌표가 달라 서로 다른 군집이 이 그림에서는 겹칠 수 있습니다.',11.5,col=muted)
    save(fig,pdf,n+'_clusters')

if __name__=='__main__':
    items=[('Overlay',main),('Reference',lambda n,pdf:detail(n,pdf,True)),('Clusters',atlas),('Five_masks',grid),('Per_fold',detail)]
    for tag,fn in items:
        if len(sys.argv)>1 and tag not in sys.argv:continue
        with PdfPages(ROOT/f'{tag}_Shared_UMAP.pdf') as pdf:
            for n in NAMES:
                fn(n,pdf)
                print(tag,n,flush=True)
