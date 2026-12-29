"""Render the joint view, fixed clustering grids and per-group paired close-ups."""
from types import SimpleNamespace
import textwrap
import sys
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
import plot
from volume_maps import text,rule,legend,dots,panels,INK,MID,GRAY,ORANGE,PURPLE,GREEN,BLUE,RULE,HEAD,COL
from baseline import HERE,ROOT,NAMES,cached,hits,OLD,ex,np,pd

FIG=HERE/'figures'
plot.SAVE=FIG


def joint(n,pdf):
    z=np.load(ROOT/f'{n}_joint.npz')
    real,a,b=z['real'],z['type1'],z['type2']
    g=ex.REP[n]
    r=OLD.loc[n,g]
    assert len(a)==len(b)==30000
    f=plt.figure(figsize=(15.6,7.24))
    f.text(.5,.925,n+'   ·   Joint UMAP',weight='bold',family=plot.serif,size=26,ha='center')
    plot.legend(f,.842,[('Real Train / Type 1','o',plot.blue),('Scenario expansion / Type 2','D',plot.purple)],14.4,plot.serif)
    for j,label in enumerate([f'Real Train   (n = {len(real):,})','Ours   (n = 60,000)']):
        left=.021+.488*j
        f.text(left+.234,.77,label,weight='bold',size=17.5,ha='center',family=plot.serif)
        ax=plot.axes(f,[left,.176,.47,.568],np.vstack([real,a,b]))
        for sp in ax.spines.values():
            sp.set_edgecolor(INK)
        if j==0:
            plot.dots(ax,real,plot.blue,size=2.9,alpha=.34,hull=True)
        else:
            plot.dots(ax,a,plot.blue,size=2.1,alpha=.29,hull=True)
            plot.dots(ax,b,plot.purple,'D',2.3,.26,True)
    count=len(pd.read_csv(ROOT/f'{n}_{g}/selected.csv'))+len(ex.cards((n,g,0)))
    text(f,.5,.123,f'가린 집단    {r.group}      /      Type 1과 Type 2 각각 30,000행      /      Type 2 시나리오 {count}개',12.5,INK,True,'center')
    text(f,.5,.076,f'학습 실측과 두 합성표의 공통 변수 {plot.cols[n]}개로 좌표를 함께 정했다. 가린 실측은 이 그림에 포함하지 않았다.',11.5,MID,False,'center')
    text(f,.5,.035,'점선은 빈 공간도 포함하는 외곽선이다. 설명 검증을 보류한 시나리오도 포함했다. 실제 도달 여부는 군집을 나눈 변수로 따로 판정했다.',11,MID,False,'center')
    plot.finish(f,pdf,n+'_joint')


def get(n,g,r):
    real,labels,old=cached(n,g)
    one,prior=hits(n,g)
    updated=np.load(ROOT/f'{n}_{g}/audit.npz')
    only=updated['only']
    assert (one.sum(),prior.sum(),(prior&~one).sum())==(r.type1,r.type2_old,r.old_only)
    assert np.array_equal(updated['after']&~one,only)
    assert (updated['after'].sum(),only.sum())==(r.type2,r.type2_only)
    added=np.load(ROOT/f'{n}_{g}/new_xy.npy')
    mixed=np.concatenate([old[1,:15000],added])
    assert len(mixed)==30000 and np.isfinite(mixed).all()
    return SimpleNamespace(real=real,train=real[labels!=g],held=real[labels==g],one=old[0],
                           old=old[1],mixed=mixed,prior=prior&~one,only=only,r=r)


def draw_panels(f,z,top,left,step,w,height,limits,previous=False,zoom=False):
    r=z.r
    highlight=z.prior if previous else z.only
    counts=[r.hidden,r.type1,r.type2_old if previous else r.type2,int(highlight.sum())]
    size=1.45 if zoom else 1
    for i in range(4):
        ax=panels(f,[left+i*step,top-height,w,height],limits)
        if i==3:
            dots(ax,z.real,'#b6c2ce',1.5*size,.28)
            dots(ax,z.held[highlight],'white',8*size,.80)
            dots(ax,z.held[highlight],GREEN,4.6*size,.88)
        else:
            dots(ax,z.train,GRAY,1.35*size,.27)
            dots(ax,z.held,ORANGE,2.7*size,.54)
            if i==1:
                dots(ax,z.one,BLUE,1.45*size,.34)
            if i==2:
                dots(ax,z.old if previous else z.mixed,PURPLE,1.45*size,.34,'D')
        caption=f'가린 실측  {r.hidden:,}건' if not i else f'{counts[i]:,}건  ·  {counts[i]/r.hidden:.1%}'
        text(f,left+i*step+w/2,top-height-(.024 if zoom else .014),caption,
             12.4 if zoom else 11.4,COL[i],True,'center')


def headings(f,left,step,w,y,bar):
    for k in range(4):
        text(f,left+k*step+w/2,y,HEAD[k],12.5,COL[k],True,'center')
        rule(f,left+k*step,bar,w,COL[k],.0024)


def grid(n,rows,pdf):
    f=plt.figure(figsize=(14.8,15.6))
    t=pd.DataFrame([x.r._asdict() for x in rows])
    limits=np.vstack([rows[0].real,*[xy for z in rows for xy in (z.one,z.mixed,z.old)]])
    text(f,.026,.966,f'{n}   /   가린 군집에서 Type 2만 도달한 실제 사례',22,INK,True)
    text(f,.975,.965,'군집을 나눈 UMAP   ·   유형별 30,000행',13,MID,True,'right')
    text(f,.026,.931,f'각 줄에서 다른 군집 하나를 가렸다. 가린 실측 {t.hidden.sum():,}건 중 Type 2만 도달한 수는 기존 {t.old_only.sum():,}건에서 이번 {t.type2_only.sum():,}건으로 바뀌었다.',13,MID)
    legend(f,.895,12)
    left,step,w=.228,.1885,.179
    headings(f,left,step,w,.854,.837)
    text(f,.026,.854,'가린 군집의 특징',13,INK,True)
    rule(f,.025,.837,.192,INK,.0024)
    for z in rows:
        r=z.r
        top=.832-r.fold*.153
        title='\n'.join(textwrap.wrap(r.group,14,break_long_words=False))
        text(f,.026,top-.041,title,13.1,INK,True)
        text(f,.026,top-.084,f'시나리오  {r.scenarios_old}개 → {r.scenarios_old+r.scenarios_added}개',11.3,MID)
        text(f,.026,top-.106,f'Type 2만  {r.old_only:,} → {r.type2_only:,}건',11.4,GREEN,True)
        draw_panels(f,z,top-.003,left,step,w,.116,limits)
        rule(f,.025,top-.150,.949)
    text(f,.026,.054,'마지막 열에서 전체 실측을 회색으로 깔고 Type 1이 놓친 실측 중 Type 2가 도달한 행을 초록색으로 표시했다. 비율은 가린 군집 전체 기준이다.',11,MID)
    text(f,.026,.029,'Type 1은 기존 행을 유지했다. Type 2의 절반을 새로운 시나리오에 배정했다. 실제 도달 여부는 UMAP 투영 전 변수와 주변 실측의 군집으로 판정했다.',11,MID)
    plot.finish(f,pdf,n+'_clusters')


def zoom(n,z,pdf):
    r=z.r
    f=plt.figure(figsize=(16,10.4))
    text(f,.03,.946,f'{n}   /   {r.group}',22,INK,True)
    text(f,.97,.945,'군집을 나눈 UMAP   ·   유형별 30,000행',13,MID,True,'right')
    text(f,.03,.881,f'가린 실측 {r.hidden:,}건 중 Type 2만 도달한 수는 {r.old_only:,}건에서 {r.type2_only:,}건으로 바뀌었다. 새로 도달한 {r.gained:,}건과 놓치게 된 {r.lost:,}건을 합산하면 {r.net:+,}건이다.',14,MID)
    legend(f,.818,12.5)
    left,step,w=.137,.211,.201
    text(f,.03,.76,'시나리오 수',12.2,INK,True)
    headings(f,left,step,w,.76,.736)
    rule(f,.03,.736,.096,INK,.003)
    for i,(name,num) in enumerate([('기존',r.scenarios_old),('다양화',r.scenarios_old+r.scenarios_added)]):
        top=.722-i*.295
        text(f,.03,top-.089,name,14.4,MID,True)
        text(f,.03,top-.141,f'{num}개',18,INK,True)
        draw_panels(f,z,top,left,step,w,.23,z.held,previous=not i,zoom=True)
    rule(f,.03,.13,.94,RULE,.0015)
    text(f,.03,.09,'같은 위치와 배율에서 가린 실측을 모두 표시했다. 화면 밖의 합성 행도 평가에 포함했다. Type 1은 두 줄 모두 같은 행이다.',11.5,MID)
    text(f,.03,.052,'마지막 열의 초록색은 Type 1이 놓친 실측 중 Type 2가 도달한 행이다. 실제 도달 여부는 UMAP 투영 전의 변수로 계산했다.',11.5,MID)
    if r.fold==ex.REP[n]:
        f.savefig(FIG/f'{n}_comparison.png',dpi=160)
    pdf.savefig(f,dpi=165)
    plt.close(f)


def clusters():
    df=pd.read_csv(HERE/'results/result.csv')
    records=[]
    with PdfPages(HERE/'Clustering_UMAP.pdf') as whole, PdfPages(HERE/'Compare_clusters.pdf') as big:
        for n in NAMES:
            rows=[get(n,r.fold,r) for r in df[df.dataset==n].sort_values('fold').itertuples()]
            grid(n,rows,whole)
            centers=KMeans(n_clusters=5,n_init=30,random_state=1227).fit(rows[0].real)
            np.testing.assert_array_equal(centers.labels_,cached(n,0)[1])
            for z in rows:
                zoom(n,z,big)
                g=z.r.fold
                radius=cKDTree(z.held).query(z.held,k=[6])[0][:,0]+1e-8
                a=dict(dataset=n,fold=g,group=z.r.group,hidden=z.r.hidden)
                for label,xy in [('type1',z.one),('prior',z.old),('diverse',z.mixed)]:
                    a[label+'_near']=int((cKDTree(xy).query(z.held)[0]<=radius).sum())
                    a[label+'_inside']=int((centers.predict(xy)==g).sum())
                records.append(a)
            print(n,'grid and enlarged comparisons',flush=True)
    pd.DataFrame(records).to_csv(HERE/'results/projection.csv',index=False)


if __name__=='__main__':
    if 'joint' in sys.argv or len(sys.argv)==1:
        with PdfPages(HERE/'Joint_UMAP.pdf') as pdf:
            for n in NAMES:
                joint(n,pdf)
    if 'cluster' in sys.argv or len(sys.argv)==1:
        clusters()
