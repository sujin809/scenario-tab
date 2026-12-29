"""Show every point. Within a split, the left and right views reuse one joint fit."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from plot_mask import plt, PdfPages, INK, MUTED, EDGE, GRAY, BLUE, ORANGE, PURPLE
from type2_maps import label

plt.rcParams['font.family']='Noto Sans CJK JP'
HERE=Path(__file__).resolve().parent
WORK=Path(os.environ['COH'])
OLD=Path(os.environ['DIAG'])
NAMES=('Credit','Adult','Shoppers')
GREEN='#00766B'


def legend(fig,y):
    keys=[(GRAY,'학습에 쓴 실측'),(ORANGE,'가린 군집의 실측'),(PURPLE,'Type 2 합성 30,000행')]
    fig.legend([Line2D([],[],marker='o',ms=9,ls='',color=c) for c,_ in keys],[s for _,s in keys],
               loc='center',bbox_to_anchor=(.5,y),ncol=3,fontsize=14,handlelength=.85,
               frameon=False,columnspacing=3,labelcolor=INK)


def points(fig,x,y,width,arr,classes,colors,sizes,show,ratio=1.78):
    w,h=fig.get_size_inches()
    ax=fig.add_axes([x,y,width,width*w/h/ratio])
    xmid,ymid=(arr.min(axis=0)+arr.max(axis=0))/2
    dx,dy=np.ptp(arr,axis=0)
    r=max(dx/ratio,dy)*.535
    ax.set(xlim=(xmid-ratio*r,xmid+ratio*r),ylim=(ymid-r,ymid+r),xticks=[],yticks=[],facecolor='#fcfdff')
    for s in ax.spines.values():s.set_color(EDGE)
    # Random z-order keeps a dense layer from hiding all other sources.
    order=np.random.default_rng(1227).permutation(len(arr))
    ix=order[np.isin(classes[order],show)]
    tags=classes[ix]
    scale=(width*w/5.6)**2
    ax.scatter(*arr[ix].T,c=np.array(colors)[tags],s=scale*np.array(sizes)[tags],
               lw=0,edgecolors='none',rasterized=True)


def line(fig,y):
    fig.add_artist(Line2D([.032,.968],[y,y],transform=fig.transFigure,color=EDGE,lw=1))


def benchmark():
    df=pd.read_csv(HERE/'results/benchmark.csv').query('method=="Ours"').set_index('dataset')
    fig=plt.figure(figsize=(14.2,15.8),facecolor='white')
    label(fig,.035,.962,'실험 1    /    관측한 상황을 재현한 Type 1',25,INK,'bold')
    label(fig,.965,.958,'JOINT UMAP',14,MUTED,'bold','right')
    label(fig,.035,.922,'같은 줄은 두 표를 함께 적합한 한 지도다. 예측할 정답 열은 좌표 계산에서 제외했다.',14,MUTED)
    line(fig,.898)
    for j,n in enumerate(NAMES):
        with np.load(WORK/f'{n}_bench.npz') as f:a,b=f['real'],f['one']
        arr=np.vstack([a,b])
        if np.ptp(arr[:,0])<np.ptp(arr[:,1]):arr=arr[:,::-1]
        classes=np.repeat([0,1],[len(a),len(b)])
        row=df.loc[n]
        y=.642-.282*j
        label(fig,.035,y+.228,n,19,INK,'bold')
        label(fig,.266,y+.228,f'평가용 실측   {len(a):,}행',14,MUTED,'bold','center')
        label(fig,.735,y+.228,f'Type 1   {len(b):,}행',14,BLUE,'bold','center')
        for i,x in enumerate([.035,.507]):
            points(fig,x,y,.458,arr,classes,[to_rgba('#667F98',.65),to_rgba(BLUE,.52)],[3.8,3.4],[i],2.07)
        values=f'Pairwise TVD   {row.pair:.4f}         C2ST   {row.c2st:.4f}         AUC   {row.auc:.4f}         F1   {row.f1:.4f}'
        label(fig,.5,y-.021,values,13,INK,'bold','center')
    fig.savefig('figures/Experiment1.png',dpi=140)
    fig.savefig('Experiment1_UMAP.pdf',dpi=170)
    plt.close(fig)


def draw(fig,x,y,width,row,stage,overlay=True):
    n,g=row.dataset,row.fold
    root=WORK if stage=='coherence' else OLD
    xy=np.load(root/f'{n}_{g}_joint.npy')
    idx=np.load(WORK/f'{n}_{g}/indices.npz')
    tags=np.repeat(np.arange(3),[len(idx['train']),len(idx['test']),30000])
    assert len(tags)==len(xy) and len(idx['test'])==row.held
    colors=[to_rgba('#7890a8',.46),to_rgba(ORANGE,.88),to_rgba(PURPLE,.39)]
    points(fig,x,y,width,xy,tags,colors,[1.75,2.95,1.65],[0,1,2] if overlay else [0,1])


def comparison(data):
    with PdfPages('Compare_UMAP.pdf') as pdf:
        for n in NAMES:
            fig=plt.figure(figsize=(15.6,22),facecolor='white')
            label(fig,.031,.967,n+'    /    시나리오를 바꾸면 가린 군집에 더 가까워질까?',25,INK,'bold')
            label(fig,.031,.936,'각 줄은 같은 군집을 가린 실험이다. 양쪽 모두 실측과 합성 행을 함께 적합했다. 좌표는 그림마다 독립적이다.',14,MUTED)
            legend(fig,.905)
            line(fig,.886)
            for x,title in zip([.031,.392,.783],['가린 군집의 대표 특징','이전 시나리오','관계의 일관성을 확인한 시나리오']):
                label(fig,x,.864,title,15,INK,'bold','left' if x<.1 else 'center')
            for row in data[data.dataset==n].itertuples():
                y=.706-.16*row.fold
                label(fig,.031,y+.101,row.trait.replace('직종과 고용 형태 모두 미기재','직종·고용 형태 미기재'),12.4,INK,'bold')
                label(fig,.031,y+.076,f'가린 실측  {row.held:,}건',12,MUTED)
                label(fig,.031,y+.048,'복원 건수 변화',11,MUTED)
                delta=row.two_hit-row.previous_hit
                label(fig,.031,y+.025,f'{delta:+,}건' if delta else '변화 없음',17,GREEN if delta>0 else INK,'bold')
                for x,stage,total in zip([.207,.598],['previous','coherence'],[row.previous_hit,row.two_hit]):
                    draw(fig,x,y,.369,row,stage)
                    label(fig,x+.1845,y-.014,f'원래 변수에서 복원   {total:,}건   ({total/row.held:.1%})',
                          12,INK,'bold','center')
            line(fig,.036)
            label(fig,.031,.018,'복원은 가린 실제 행 근처에 합성 행이 있으면서 그 합성 행의 가장 가까운 실제 이웃 15개 중 8개 이상이 가린 군집인 경우다.',12,MUTED)
            fig.savefig(f'figures/{n}.png',dpi=130)
            pdf.savefig(fig,dpi=160)
            plt.close(fig)


def detail(data):
    with PdfPages('Type2_by_group.pdf') as pdf:
        for n in NAMES:
            for row in data[data.dataset==n].itertuples():
                fig=plt.figure(figsize=(16,9),facecolor='white')
                label(fig,.032,.933,n+'    /    '+row.trait+' 중심 군집을 가린 경우',23,INK,'bold')
                label(fig,.968,.928,'JOINT UMAP',15,MUTED,'bold','right')
                legend(fig,.842)
                for overlay,x,txt in [(False,.032,'학습에서 뺀 실제 군집'),(True,.51,'같은 좌표 위에 Type 2를 추가한 결과')]:
                    label(fig,x+.229,.755,txt,16,INK,'bold','center')
                    draw(fig,x,.245,.458,row,'coherence',overlay)
                line(fig,.201)
                for x,txt,num,c in [
                    (.032,'가린 실측',f'{row.held:,}건',ORANGE),
                    (.256,'가린 실측 중 Type 2가 복원한 사례',f'{row.two_hit:,}건   ({row.two_hit/row.held:.1%})',PURPLE),
                    (.563,'그중 Type 1이 놓친 사례',f'{row.only:,}건',GREEN),
                    (.818,'학습표와의 혼합률',f'{row.mixing:.1%}',INK)]:
                    label(fig,x,.159,txt,13,MUTED)
                    label(fig,x,.099,num,20,c,'bold')
                label(fig,.032,.036,'양쪽은 학습 실측, 가린 실측과 Type 2를 함께 적합한 지도다. 복원과 이웃 혼합률은 투영 전 변수에서 계산했다.',12,MUTED)
                if n=='Shoppers' and row.fold==3:fig.savefig('figures/Shoppers_example.png',dpi=150)
                pdf.savefig(fig,dpi=150)
                plt.close(fig)


if __name__=='__main__':
    if 'benchmark' in sys.argv:benchmark()
    if 'two' in sys.argv:
        data=pd.read_csv('results/comparison.csv')
        comparison(data)
        detail(data)
