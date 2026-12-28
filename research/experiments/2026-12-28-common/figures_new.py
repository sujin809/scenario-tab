"""Reuse the exact plotting functions for the joint maps. No map for the hidden group."""
from pathlib import Path
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import os,sys
import main_figure as main
import viewer
import plot as legacy

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ['OUT'])
SRC=Path(os.environ['SRC'])
RES=HERE/'results'
FIG=HERE/'figures'
DIMS={'Credit':(20,23),'Adult':(12,12),'Shoppers':(16,16)}
main.DIMS=viewer.DIMS=DIMS
main.HERE=viewer.HERE=legacy.ROOT=HERE
legacy.FIG=FIG
viewer.INFO={
    'Credit':('4~8월 상환 기록과 인구·한도 특성','월별 청구액·납부액과 9월 기록 포함'),
    'Adult':('공통 열의 순위 변환과 유클리드 거리','공통 열의 범위 조정과 맨해튼 거리'),
    'Shoppers':('공통 열의 순위 변환과 유클리드 거리','공통 열의 범위 조정과 맨해튼 거리')}
groups=pd.read_csv(RES/'groups.csv').merge(pd.read_csv(RES/'splits.csv'),on=['dataset','fold'],validate='1:1')

def get(n,g):
    rows=int(groups[(groups.dataset==n)&(groups.fold==g)].training.iloc[0])
    matrices=[]
    for tag in ['joint','attributes']:
        with np.load(OUT/n/f'fold{g}'/f'{tag}.npz') as data:
            obj=dict(data)
        assert set(obj)=={'real','type1','type2'}
        for key,xy in obj.items():
            assert xy.shape==(rows if key=='real' else 10000,2) and np.isfinite(xy).all()
        matrices.append(obj)
    return matrices

def all_maps():
    with PdfPages(HERE/'Joint_UMAP_all.pdf') as pdf:
        for n in DIMS:
            for g in range(5):
                r=groups[(groups.dataset==n)&(groups.fold==g)].iloc[0]
                f=main.panel_set({n:get(n,g)})
                f.texts[1].set_text(f'{r.training:,} real training rows    ·    {r.held:,} held out')
                f.texts[-1].remove()
                legacy.note(f,.5,.037,f'학습에서 가린 집단    {r.group}    ·    실측 학습표와 합성표를 함께 투영했다. 두 패널의 좌표계는 독립적이다.',10,ha='center')
                pdf.savefig(f,dpi=200)
                plt.close(f)

def main_maps():
    parts=[]
    for n in DIMS:
        for g in range(5):
            a=pd.read_csv(OUT/n/f'fold{g}/gen.csv')
            parts.append(dict(dataset=n,fold=g,absent=int(a.loc[a.train_hits==0,'allocation'].sum())))
    df=pd.DataFrame(parts)
    df['main']=df.groupby('dataset').absent.rank(ascending=False,method='first')==1
    df.merge(groups,on=['dataset','fold']).to_csv(RES/'panels.csv',index=False)
    selected=df[df.main].set_index('dataset').fold.to_dict()
    data={n:get(n,selected[n]) for n in DIMS}
    main.export(data,HERE)
    viewer.read_maps=lambda n:data[n]
    viewer.write()
    file=HERE/'Joint_UMAP.html'
    doc=file.read_text().replace('같은 행을 두 가지 특성 구성으로 비교합니다.', '같은 행을 두 가지 방식으로 투영했습니다.').replace(
        '오른쪽에서는 특성과 전처리, 거리 함수, 시드가 함께 달라집니다.',
        'Adult와 Shoppers는 같은 열을 씁니다. 오른쪽은 전처리, 거리 함수, 시드가 달라지고 Credit은 9월도 포함합니다.')
    for n,g in selected.items():
        r=groups[(groups.dataset==n)&(groups.fold==g)].iloc[0]
        doc=doc.replace(f'<h2>{n}</h2>',f'<h2>{n}</h2><p>가린 집단　{r.group} ({r.held:,}행)</p>')
    file.write_text(doc)

def other_maps():
    with PdfPages(HERE/'Type1_UMAP.pdf') as pdf:legacy.baseline(pdf)
    palette=['#1178AA','#117761','#D87529','#8A40AB','#C03864']
    fig=plt.figure(figsize=(15,7.3),facecolor='white')
    legacy.note(fig,.035,.935,'실측 전체에서 다시 나눈 다섯 군집',23,True)
    legacy.note(fig,.035,.872,'정답과 미래 정보는 제외했다. 각 색의 군집을 한 번씩 가리고 나머지 네 군집으로 학습했다. 색은 데이터셋 안에서만 구분한다.',12)
    for j,(n,dim) in enumerate(DIMS.items()):
        points=np.load(SRC/n/'layout.npy')
        labels=np.load(SRC/n/'labels1227.npy')
        x=.035+j*.32
        ax=fig.add_axes([x,.323,.293,.446])
        ax.set_xticks([]);ax.set_yticks([])
        ax.set_aspect('equal',adjustable='datalim')
        for spine in ax.spines.values():spine.set_color('#CCD6DE')
        legacy.note(fig,x,.804,f'{n}    ·    {len(labels):,}행    ·    {dim[0]}개 특성',14,True)
        for g,color in enumerate(palette):
            r=groups[(groups.dataset==n)&(groups.fold==g)].iloc[0]
            xy=points[labels==g]
            assert len(xy)==r.held
            ax.scatter(*xy.T,s=2,c=color,alpha=.52,edgecolors='none',rasterized=True)
            y=.276-.048*g
            fig.add_artist(Line2D([x+.005],[y],marker='o',markersize=9,color=color,transform=fig.transFigure))
            legacy.note(fig,x+.017,y,r.group,10)
            legacy.note(fig,x+.287,y,f'{r.held:,}',10,True,ha='right')
    fig.savefig(FIG/'clusters.png',dpi=185)
    fig.savefig(HERE/'clusters.pdf',dpi=240)
    plt.close(fig)
if __name__=='__main__':
    if 'other' in sys.argv:other_maps()
    elif 'main' in sys.argv:main_maps()
    elif 'all' in sys.argv:all_maps()
    else:main_maps();all_maps()
