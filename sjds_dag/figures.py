from report import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from scipy.spatial import ConvexHull

plt.rcParams.update({'pdf.fonttype':3,'font.family':'DejaVu Sans'})
navy,sea,ink,slate,pale=['#'+v for v in (navy,sea,ink,slate,pale)]
colors=['#496880','#1374BA','#8B46BC','#008974']
bg='#F3F7FA'
mar=.055
def text(f,x,y,value,size=12,color=ink,bold=False,align='left'):
    font=None
    if any(ord(c)>12000 for c in value):
        font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc')
    f.text(x,y,value,ha=align,va='center',fontsize=size,color=color,fontweight='bold' if bold else 'normal',fontproperties=font)
def box(f,x,y,w,h,c):
    f.add_artist(Rectangle((x,y),w,h,fc=c,ec='none',transform=f.transFigure,zorder=-10))
def page(num,heading,sub):
    f=plt.figure(figsize=(13.4,10.4),facecolor='white')
    box(f,0,.991,1,.009,navy)
    box(f,mar,.991,.17,.009,sea)
    text(f,mar,.950,'SJDS    /    ADAPTIVE DAG                                     '+('BENCHMARK' if num==1 else 'SHARED UMAP'),10,sea,True)
    text(f,.945,.950,f'0{num}   /   04',10,slate,True,'right')
    text(f,mar,.898,heading,23,navy,True)
    text(f,mar,.851,sub,12,slate)
    return f
def table():
    f=page(1,'Type 1   |   관측 집단 생성 성능','데이터셋별 합성 10,000행을 기존 실제 평가표에서 비교했다. 진한 녹색은 각 지표의 최선값이다.')
    x=[.071,.204,.485,.606,.723,.839,.932]
    y=.798
    box(f,mar,y-.018,.89,.036,navy)
    for j,v in enumerate(['데이터셋','생성 방법','Pair TVD ↓','C2ST → 0.5','AUC ↑','F1 ↑','학습 일치율']):
        text(f,x[j],y,v,10.6,'white',True,'left' if j<2 else 'right')
    y-=.035
    for name in names:
        group=df[df.dataset==name]
        win=best(group)
        for i,(_,r) in enumerate(group.iterrows()):
            hi=r.source=='new'
            box(f,mar,y-.013,.89,.026,pale if hi else bg if i%2==0 else 'white')
            if not i:text(f,x[0],y,name,11.4,navy,True)
            text(f,x[1],y,r.method,10.5,sea if hi else ink,hi)
            for j,k in enumerate(metrics+['copy']):
                bestval=j<4 and win[j]==r[k]
                if bestval:box(f,x[j+2]-.073,y-.012,.082,.024,sea)
                text(f,x[j+2],y,f'{r[k]:.4f}' if j<4 else f'{r[k]:.2%}',10.6,'white' if bestval else ink,hi or bestval,'right')
            y-=.0277
        y-=.009
    box(f,mar,.093,.89,.001,'#C6D6E3')
    text(f,mar,.069,'Adaptive DAG만 이번에 생성했다. 기존 값은 저장된 단일 시드 결과다. AUC와 F1은 합성표로 학습한 로지스틱 회귀의 실제 평가값이다.',10.4,slate)
    text(f,mar,.038,'C2ST는 0.5에 가까울수록 좋다. GReaT*는 미세조정 없이 제한 디코딩을 적용했다. 학습 일치율은 타깃 포함 전체 행 기준이다.',10.4,slate)
    return f

def plot(name,i):
    detail={
        'Adult':['연령 59~66세','연령을 59~66세로 확장하고 민간 고용과 비법인 자영업 집단에 각각 5,000행을 배정했다.'],
        'Credit':['두 수치 범위 확장','신용한도 81만~100만 대만달러에 연령 50~57세 또는 최근 청구액 62.7만~72.6만을 결합했다.'],
        'Shoppers':['관리 페이지 8~15회','관리 페이지 수를 8~15회로 확장하고 정보 페이지 수 0회와 1회 집단에 각각 5,000행을 배정했다.']}
    pt=pd.read_csv(root/name/'points.csv')
    coords=[g[['x','y']].values for _,g in pt.groupby('kind')]
    rows=audit[audit.dataset==name]
    assert list(map(len,coords))==[int(rows.real_train_n.iloc[0]),10000,10000,10000]
    assert np.isfinite(pt.values).all()
    assert not pt.duplicated(['kind','row_id']).any()
    f=page(i,f'{name}   |   실제 학습표와 합성표의 분포',detail[name][1])
    xy=pt[['x','y']].values
    lo,hi=xy.min(0),xy.max(0)
    padding=(hi-lo)*.04
    def panel(left,base,width,height,types,small=False):
        a=f.add_axes([left,base,width,height],facecolor='#F7F9FB')
        a.set(xticks=[],yticks=[],xlim=(lo[0]-padding[0],hi[0]+padding[0]),ylim=(lo[1]-padding[1],hi[1]+padding[1]))
        for line in a.spines.values():line.set_color('#E2EBF0')
        if small:
            a.scatter(*coords[0].T,s=1.1,c='#90A8BD',alpha=.20,linewidths=0,rasterized=True)
        for j in types:
            z=coords[j]
            c=colors[j]
            if not small:
                h=z[ConvexHull(z).vertices]
                a.fill(*h.T,color=c,alpha=.035)
                h=np.vstack([h,h[0]])
                a.plot(*h.T,c=c,lw=.65,ls='--',alpha=.66)
            a.scatter(*z.T,c=c,s=1.55 if small else (2 if j<2 else 2.9),alpha=.36 if small else (.22 if j==0 else .32),
                      marker=['o','o','D','^'][j],linewidths=0,rasterized=True)
    text(f,mar,.792,'Real train',14,navy,True)
    text(f,.489,.792,f'{len(coords[0]):,} rows',11,slate,False,'right')
    text(f,.511,.792,'Adaptive DAG',14,navy,True)
    text(f,.945,.792,'30,000 rows',11,slate,False,'right')
    panel(mar,.433,.434,.333,[0])
    panel(.511,.433,.434,.333,[1,2,3])
    for j,row in enumerate(rows.itertuples(),1):
        x=mar+(j-1)*.302
        box(f,x,.377,.009,.016,colors[j])
        text(f,x+.015,.385,f'Type {j}',12.4,colors[j],True)
        text(f,x+.087,.385,['관측 집단','미관측 조합',detail[name][0]][j-1],11.4,ink,True)
        panel(x,.141,.286,.214,[j],True)
        text(f,x,.115,f'{row.cards} cards    /    {row.unique:,} unique rows',10,slate,True)
    box(f,mar,.088,.89,.001,'#C6D6E3')
    text(f,mar,.061,'각 유형은 10,000행이며 아래 패널의 회색 점은 실제 학습 행이다. 모든 패널이 타깃을 포함한 동일한 2차원 투영을 공유한다.',10.6,slate)
    text(f,mar,.030,'UMAP     /     Manhattan       •       30 neighbors       •       min_dist 0.12       •       seed 1215',9.4,slate)
    return f

with PdfPages(out/'SJDS_DAG_Report.pdf') as pdf:
    fig=table()
    fig.savefig(out/'SJDS_DAG_Benchmark.png',dpi=180)
    pdf.savefig(fig,dpi=200)
    plt.close(fig)
    for i,name in enumerate(names,2):
        fig=plot(name,i)
        fig.savefig(out/(name+'_DAG_UMAP.png'),dpi=190)
        pdf.savefig(fig,dpi=200)
        plt.close(fig)
