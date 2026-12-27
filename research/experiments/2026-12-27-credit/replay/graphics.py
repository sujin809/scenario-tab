from summary import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams['font.family']=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
plt.rcParams['pdf.fonttype']=3
u=np.load('saved/map1227.npy');y=np.load('hidden/cluster.npy')
navy='#142D46'; dim='#435E75';green='#00796F';blue='#405DB4';gold='#CA5720';gray='#B6C4D4'
cols=['#6656BB','#00796F','#BC558C','#CC591A','#347EAE']
order=[1,3,0,2,4]
cases=['전액 납부와 이월이 섞인 고객','사용률이 높고 자주 이월한 고객','미사용·전액 납부가 잦은 고객','연체 기록이 반복된 고객','이월이 잦고 사용률은 낮은 고객']
def t(f,x,y,s,size=12,c=navy,b=False,ha='left'):
    f.text(x,y,s,fontsize=size,va='center',ha=ha,fontweight='bold' if b else 'normal',color=c,linespacing=1.4)
def rect(f,x,y,w,h,c):
    f.add_artist(Rectangle((x,y),w,h,color=c,lw=0,transform=f.transFigure,zorder=-1))
def page(title,desc,cat='CREDIT     /     시나리오별 복원과 예측'):
    f=plt.figure(figsize=(16,9),facecolor='white')
    rect(f,0,.988,1,.012,green)
    t(f,.033,.94,cat,11,green,True)
    t(f,.033,.874,title,22,navy,True)
    t(f,.034,.805,desc,12.35,dim)
    return f
def foot(f,s,v):
    rect(f,.033,.138,.934,.0014,'#CAD4DF')
    t(f,.034,.097,s,11.35,navy,True)
    t(f,.034,.047,v,10.6,dim)
def axis(f,x,y,w,h):
    ax=f.add_axes([x,y,w,h])
    ax.set_xlim(-7.2,15.8);ax.set_ylim(-7.7,15.4);ax.set_aspect('equal','box')
    ax.spines[:].set_visible(False);ax.set_xticks([]);ax.set_yticks([]);ax.set_facecolor('#F4F7FB')
    return ax
def mark(ax,m,c,size=1.5,alpha=.75):
    ax.scatter(*u[m].T,edgecolors='none',s=size,alpha=alpha,c=c,rasterized=True)
def mapview():
    f=page('학습에서 군집 하나를 가릴 때마다 GPT에 새로운 학습표를 제시했다',
        '지도에서 가까운 고객을 다섯 군집으로 묶었다. 오른쪽은 연체 기록이 반복된 군집 4,417명을 가리고 나머지 25,583명으로 생성한 사례다.')
    for x,title in zip([.032,.351],['실제 고객 30,000명','위쪽 군집 전원 제외']):
        ax=axis(f,x,.208,.298,.486)
        for j in order:
            if x>.1 and j==3:continue
            mark(ax,y==j,cols[j],2)
        for j,(a,b) in enumerate([(4.5,7.4),(5,-4.3),(11.3,-1.8),(5.7,11.4),(-5.5,5.3)]):
            ax.text(a,b,('제외' if x>.1 and j==3 else pos[j]),c=cols[j],fontsize=10.5,ha='center',fontweight='bold',bbox=dict(fc='white',ec='none',alpha=.88,pad=2.3))
        t(f,x+.149,.728,title,13.1,navy,True,'center')
    rect(f,.672,.205,.294,.551,'#EDF4F6')
    t(f,.691,.711,'GPT가 받은 정보',13.5,green,True)
    t(f,.691,.628,'남은 고객의 4~8월 납부 상태,\n한도 대비 청구액과 월간 변화의 빈도',11.8,navy)
    t(f,.691,.53,'GPT가 먼저 제안한 상황',13.5,green,True)
    t(f,.691,.445,'청구액은 한도의 20% 미만이지만\n연체 표시와 납부액 0이 반복되는 경우',11.8,navy)
    t(f,.691,.346,'평가할 때 확인한 변화',13.5,green,True)
    t(f,.691,.27,'8월에 이월한 고객 중\n9월에 연체가 표시된 사람을 찾았다.',11.8,navy)
    foot(f,'한 번에 한 군집 전체를 제외했다. GPT에 가린 고객의 기록, 군집 이름, 평가 과제, 9월 정답은 제공하지 않았다.',
        '지도는 4~8월의 월별 납부 상태, 한도 대비 청구액·납부액 등 15개 특성으로 만들었다. 오른쪽의 빈 공간은 해당 집단을 학습에 사용하지 않았음을 보여 준다.')
    return f
def covpage(g):
    bestrow=best(g);a=bestrow.arm
    f=page(f'{pos[g]} 군집    /    {cases[g]} {int((y==g).sum()):,}명을 가린 경우',
            '아래는 첫 반복의 실제 고객이다. 회색은 학습 고객, 주황색은 가린 고객이다. 파랑과 초록은 그중 가까운 합성 이웃이 생긴 고객이다.')
    mem=np.load(f'saved/cov{g}_101.npz')
    armset=['type1','fixed',a]
    for x,arm,title,co in zip([.032,.348,.664],armset,['Type 1   기존 분포 재현','기존 고사용률 시나리오','GPT 제안 중 복원 인원 최다'],[blue,blue,green]):
        ax=axis(f,x,.305,.301,.378)
        mark(ax,y!=g,gray,1.1,.48)
        mask=np.zeros(len(y),dtype=bool);mask[y==g]=mem[arm]
        mark(ax,(y==g)&~mask,'#EA8A47',2.5,.8);mark(ax,mask,co,3.7,.93)
        t(f,x+.15,.723,title,13,co,True,'center')
        t(f,x+.15,.255,f'첫 반복    {mask.sum():,}명',12,navy,True,'center')
        t(f,x+.15,.207,f'3회 평균   {row(g,arm).covered:,.0f}명  ({row(g,arm).fraction:.1%})',11.5,dim,False,'center')
    foot(f,f'오른쪽은 GPT가 {ranks.index(a)+1}순위로 제안한 경우다. 강조한 행동은 {bestrow.label}이다.',
         '각 방식은 같은 후보에서 10,000행을 뽑았다. 오른쪽은 평가 결과를 확인한 뒤 다섯 제안 중 고른 값이다. 커버리지는 축소 전 행동 특성으로 계산했다.')
    return f
def grid(f,head,rows,widths,top=.752,rh=.074,fs=11.1,accent=None,highlight=None):
    xx=.033+.934*np.cumsum(np.array([0]+widths)/sum(widths))
    rect(f,.033,top-.075,.934,.075,navy)
    for i,s in enumerate(head):t(f,(xx[i]+xx[i+1])/2,top-.037,s,10.7,'white',True,'center')
    for j,r in enumerate(rows):
        yc=top-.078-rh*(j+.5)
        rect(f,.033,yc-rh*.48,.934,rh*.96,'#E0F2EF' if j==highlight else '#EFF4F8' if j%2==0 else '#F8FAFC')
        for i,s in enumerate(r):
            c=green if i==accent or j==highlight else navy
            t(f,(xx[i]+xx[i+1])/2,yc,str(s),fs,c,i==accent or i==0 or j==highlight,'center')
def overview():
    f=page('GPT가 먼저 고른 시나리오와 실제로 가장 넓게 복원한 시나리오는 달랐다',
          '가린 군집과 가까운 합성 이웃이 생긴 실제 고객 수를 세 번 평균했다. 군집별 마지막 열은 오른쪽의 복원 최다 제안을 적용한 경우다.')
    rows=[]
    for g in order:
        w=best(g)
        rows.append([pos[g],f'{(y==g).sum():,}명',f'{row(g,"type1").covered:,.0f}',f'{row(g,"fixed").covered:,.0f}',f'{row(g,"p1").covered:,.0f}',f'{w.covered:,.0f}  ({ranks.index(w.arm)+1}순위)',tasks_k[g],f'{row(g,"real").top100} → {w.top100}명'])
    grid(f,['가린 군집','가린 인원','Type 1','고정 시나리오','GPT 1순위','GPT 중 복원 최다','군집별 예측 과제','실측만 → 추가'],rows,[.085,.111,.079,.122,.10,.151,.199,.13],rh=.082,fs=11.9,accent=5)
    t(f,.035,.204,'다섯 군집 평균 복원율    |    Type 1  17.9%       고정 시나리오  18.5%       GPT 1순위  17.3%       다섯 제안 혼합  18.1%       사후 최다  25.4%',12,green,True)
    foot(f,'복원 최다 제안은 평가 후에 골랐다. GPT가 미리 고른 1순위와 일치한 경우는 연체 기록이 반복되는 위쪽 군집 한 곳이었다.',
      '예측 인원은 상위 100명 중 실제 변화가 발생한 고객 수다. 각 방식에서 추가한 학습 행 수를 맞췄다. 왼쪽은 과제 배정을 보류한 군집의 참고 실험이다.')
    return f
def detail(g):
    f=page(f'{pos[g]} 군집    /    {tasks_k[g]} 예측에 도움이 된 시나리오는 무엇인가?',
       f'{cases[g]}을 가렸다. 대상 {row(g,"real").eligible:,}명 중 실제 변화가 발생한 사람은 {row(g,"real").positive:,}명이었다. GPT가 제안한 순서대로 표시했다.')
    rows=[]
    for i,w in enumerate(props(g).itertuples()):
        rows.append([f'{i+1}순위',w.label,f'{w.covered:,.0f}명',f'{w.strict_cover:,.0f}명',f'{w.top100}명',f'{w.real_lo} ~ {w.real_hi}명'])
    grid(f,['GPT 순서','제안한 행동 조건','전체 표 복원','조건 충족 행만¹','100명 중 적중','실측 대비 95% 구간'],rows,[.077,.437,.111,.12,.105,.151],rh=.08,fs=10.7,highlight=ranks.index(best(g).arm))
    z=[row(g,a).top100 for a in ['real','repeat','type1','fixed','blend']]
    t(f,.035,.205,'100명 중 적중    |    실측만 {}명       실측 재추출 {}명       Type 1 추가 {}명       기존 고사용률 시나리오 {}명       다섯 제안 혼합 {}명'.format(*z),11.8,green,True)
    foot(f,'¹ 납부 상태 및 청구 조건은 각각 5개월 중 3개월 이상, 변화 조건은 4번 중 2번 이상 충족한 합성 행만으로 커버한 실제 고객 수다.',
         '초록색은 전체 합성표 기준 복원 최다 제안이다. 적중 인원은 전체 표에서 과제 대상 수를 맞춘 결과다. 구간은 고객을 2,000회 재표집했으며 다중 비교 보정 전이다.')
    return f
if __name__=='__main__':
    out=Path('notion');out.mkdir(exist_ok=True)
    with PdfPages(F/'Credit_GPT_Scenarios.pdf') as pdf:
        for i,fn in enumerate([overview,mapview]+[fn for j in order for fn in [lambda j=j:covpage(j),lambda j=j:detail(j)]]):
            f=fn()
            if i==0:f.savefig(F/'Credit_GPT_Overview.png',dpi=143)
            if i==1:f.savefig(out/'Credit_1227_UMAP.png',dpi=135)
            if i==4:f.savefig(out/'Credit_1227_Coverage.png',dpi=135)
            f.savefig(f'saved/page{i}.png',dpi=70)
            pdf.savefig(f,dpi=140)
            plt.close(f)
