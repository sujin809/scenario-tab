import os
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,Circle
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams['font.family']=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
plt.rcParams['pdf.fonttype']=3
F=Path(os.environ['F'])
def read(s):return pd.read_csv('audit/'+s+'.csv')
u=np.load('saved/map1227.npy'); y=np.load('hidden/cluster.npy')
profile=read('profiles').set_index('group'); stability=read('stability').query('seed!=1227')
history=read('history').set_index(['group','task'])
order=[1,3,0,2,4]
labels=['가운데','아래쪽','오른쪽','위쪽','왼쪽']
info=['전액 납부와 이월이 섞임','높은 사용률로 이월을 반복','미사용·전액 납부 기록이 많음','연체 기록이 반복됨','이월이 잦고 사용률은 더 낮음']
key=['carry','limit','rebill','late','late']
questions=['전액 납부 후 이월 또는 연체로 바뀔까?','청구액이 신용 한도에 도달할까?','청구액이 다시 양수가 될까?','이월 후 연체가 표시될까?','이월 후 연체가 표시될까?']
tasknames={'carry':'전액 납부 → 이월·연체','limit':'한도 미만 → 한도 이상','rebill':'청구액 0 이하 → 양수','late':'이월 → 연체','cure':'연체 → 연체 표시 없음'}
colors=['#596BD1','#007F78','#A54F9C','#CD561C','#427EB0']
navy='#122D49';dim='#425B71';teal='#007D73';bg='#F1F5F9';line='#D9E1E9';muted='#ADBAC9';gold='#C95A1B'
def txt(f,x,y,s,size=12,c=navy,b=False,ha='left'):
    f.text(x,y,s,fontsize=size,va='center',ha=ha,fontweight='bold' if b else 'normal',color=c,linespacing=1.35)
def rect(f,x,y,w,h,c):
    f.add_artist(Rectangle((x,y),w,h,color=c,edgecolor=None,lw=0,transform=f.transFigure,zorder=-1))
def dot(f,x,y,c):
    f.add_artist(Line2D([x],[y],ls='None',marker='o',ms=9,color=c,transform=f.transFigure))
def start(title,sub,k):
    f=plt.figure(figsize=(16,9),facecolor='white')
    rect(f,0,.987,1,.013,teal)
    txt(f,.035,.943,'CREDIT     /     군집별 과제 실험',11,teal,True)
    txt(f,.965,.943,f'{k:02}   /   08',11,dim,True,'right')
    txt(f,.034,.874,title,23,navy,True)
    txt(f,.035,.801,sub,12.6,dim)
    return f
def footer(f,a,b):
    rect(f,.035,.137,.93,.0016,line)
    txt(f,.035,.097,a,11.6,navy,True)
    txt(f,.035,.047,b,10.9,dim)
def axes(f,pos):
    ax=f.add_axes(pos);ax.set_aspect('equal','box')
    ax.set_xlim(-7.2,15.6);ax.set_ylim(-7.6,15.5)
    ax.spines[:].set_visible(False);ax.set_xticks([]);ax.set_yticks([])
    ax.set_facecolor('#F7F9FB')
    return ax
def mark(ax,g,col,s=1.4,alpha=.65):
    ax.scatter(*u[g].T,edgecolors='none',s=s,alpha=alpha,c=col,rasterized=True)
def map_page():
    f=start('UMAP에서 가까운 고객들은 다음 달에도 비슷하게 행동할까?',
      '실제 고객 30,000명의 4~8월 행동으로 다섯 군집을 정했다. 위치와 행동 설명은 군집을 만든 뒤 붙였다. 9월 기록은 평가에 남겨 뒀다.',1)
    ax=axes(f,[.024,.159,.35,.60])
    for j in order:mark(ax,y==j,colors[j],2.4,.7)
    for j,(x1,x2) in enumerate([(5.1,7.3),(5,-4.3),(11.5,-1.8),(6.3,11.9),(-5.5,5.8)]):
        ax.text(x1,x2,labels[j],c=colors[j],fontsize=11,fontweight='bold',ha='center',va='center',bbox={'fc':'white','ec':'none','alpha':.92,'pad':2.4})
    txt(f,.392,.737,'지도 위치와 관측된 행동',11,dim,True)
    txt(f,.621,.737,'고객 수',11,dim,True,'center')
    txt(f,.72,.737,'같은 군집 이웃',11,dim,True,'center')
    txt(f,.797,.737,'9월에 예측할 변화',11,dim,True)
    for i,j in enumerate(order):
        a=.664-.093*i
        rect(f,.382,a-.041,.583,.085,bg if i%2==0 else '#F9FBFD')
        dot(f,.398,a,colors[j])
        txt(f,.411,a+.016,labels[j],12.5,colors[j],True)
        txt(f,.411,a-.018,info[j],10.3,dim)
        txt(f,.621,a,f'{(y==j).sum():,}명',12.3,navy,True,'center')
        txt(f,.72,a,'{:.0%}'.format(profile.loc[j,'neighbor_share']),12.3,navy,True,'center')
        txt(f,.797,a,tasknames[key[j]] if j!=4 else '전용 과제 보류',11.1,navy if j!=4 else gold,True)
    txt(f,.387,.195,'왼쪽은 위쪽과 같은 과제가 후보였다. 과거에 이 변화가 더 집중된 위쪽에 먼저 배정했다.',10.7,dim)
    footer(f,'이웃은 UMAP으로 줄이기 전 15개 행동 특성에서 가장 가까운 15명을 뜻한다. 임의로 뽑을 때 같은 군집일 비율은 15~23%다.',
        '입력은 월별 납부 상태, 한도 대비 청구액·납부액이다. 나이와 성별은 제외했다. 색은 군집, 점은 고객이다. 기록이 같으면 같은 좌표에 겹친다.')
    return f
def grid(f,headers,rows,widths,y0=.717,rh=.082,fs=11.2,accent=None):
    z=np.r_[.035,.035+np.cumsum(np.array(widths)/sum(widths)*.93)]
    rect(f,z[0],y0-.04,.93,.08,navy)
    for k,q in enumerate(headers):txt(f,(z[k]+z[k+1])/2,y0,q,10.8,'white',True,'center')
    for i,row in enumerate(rows):
        a=y0-.046-rh*(.5+i)
        rect(f,z[0],a-rh*.48,.93,rh*.96,bg if i%2==0 else '#FAFBFE')
        for k,q in enumerate(row):
            c=colors[order[i]] if k==0 and len(rows)==5 else navy
            if k==accent:c=teal
            txt(f,(z[k]+z[k+1])/2,a,q,fs,c,k==0 or k==accent,'center')
def write(f,name):
    f.savefig(F/(name+'.png'),dpi=144)
    f.savefig('saved/'+name+'.png',dpi=80)
if __name__=='__main__' and not Path('audit/hits.csv').exists():
    write(map_page(),'Credit_UMAP_Groups')
def outcome(j):
    return events.query('group==@j and candidate').iloc[0]
def perf(j):
    return hits.query('group==@j and candidate and review==100').iloc[0]
def ci(j,mark='type2'):
    ref='real' if mark=='type2' else 'elsewhere'
    t=key[j]
    a=inter.query('group==@j and task==@t and arm==@mark and reference==@ref').iloc[0]
    return f'{a.delta:+d}명' if a.delta else '0명',f'{a.lo} ~ {a.hi}명'
def checks():
    f=start('군집과 과제의 연결이 9월에도 유지됐을까?',
       '4~8월의 변화가 어느 군집에 집중됐는지로 과제를 배정했다. 9월에는 같은 출발 조건을 충족한 고객끼리 비교했다.',2)
    rows=[]
    for j in order:
        e=outcome(j)
        lo=stability.query('group==@j').jaccard.min();hi=stability.query('group==@j').jaccard.max()
        rows.append([labels[j],f'{lo:.0%} ~ {hi:.0%}',tasknames[key[j]]+(' *' if j==4 else ''),f'{history.loc[(j,key[j]),"lift"]:.1f}배',
            f'{e.positives:,} / {e.eligible:,}명',f'{e.test_conditional*100:.1f}%',f'{e.other_conditional*100:.1f}%'])
    grid(f,['군집','구성원 일치도','후보 과제','과거 집중도','9월 발생 / 대상','군집 안','나머지 군집'],rows,[.079,.137,.215,.111,.163,.11,.125],fs=12.3,accent=5)
    txt(f,.036,.209,'아래쪽과 위쪽에서 차이가 뚜렷했다. 오른쪽은 청구가 재개된 고객 수가 많아도, 같은 출발 조건에서는 재개 비율이 오히려 낮았다.',12.1,navy,True)
    footer(f,'구성원 일치도는 네 번의 UMAP 재실행에서 두 군집의 합집합 중 공통 고객 비율이다. 과거 집중도는 전체 고객당 월간 발생 빈도를 나머지 군집과 비교했다.',
        '* 왼쪽은 주 과제 배정을 보류하고 같은 후보로 추가 평가했다. 군집 수를 3~8개로 바꿨을 때 4개가 가장 안정적이었다. 이번 실험은 기존 계획에 따라 5개로 진행했다.')
    return f
def downstream():
    f=start('100명을 검토할 때 실제로 해당 변화가 일어난 고객을 몇 명 찾았나?',
        '한 군집 전체를 가리고 나머지 네 군집으로 학습했다. 같은 수의 행을 추가한 뒤, 가린 실제 고객 중 과제별 예측 순위가 높은 100명을 확인했다.',3)
    rows=[]
    for j in order:
        h=perf(j)
        rows.append([labels[j],tasknames[key[j]]+(' *' if j==4 else ''),f'{h.real}명',f'{h["repeat"]}명',f'{h.type1}명',f'{h.type2}명',*ci(j)])
    grid(f,['가린 군집','예측한 변화','실측만','+ 실측 재추출','+ Type 1','+ Type 2','실측 대비¹','95% 구간¹'],rows,[.087,.217,.081,.129,.104,.104,.107,.127],fs=12.2,accent=5)
    txt(f,.036,.21,'위쪽에서 4명을 더 찾았지만 Type 1과 동률이었다. 아래쪽의 한도 도달 예측에서는 Type 2를 추가한 뒤 10명을 덜 찾았다.',12.3,navy,True)
    footer(f,'¹ Type 2 추가와 실측만 학습한 경우의 차이다. 세 번 학습한 모델의 확률을 평균했다. 같은 고객을 2,000회 재표집해 매번 100명을 다시 골랐다.',
        'Type 1은 기존 분포를 재현했다. Type 2는 연체 표시 없이 일부를 갚으며 높은 사용률을 이어 가는 상황을 강조했다. * 왼쪽은 추가 분석이다.')
    return f
def detail(j,idx):
    e=outcome(j);p=perf(j)
    eligible=['8월 전액 납부','8월 청구액이 양수이고 한도 미만','8월 청구액이 0 이하','8월 이월 상태','8월 이월 상태'][j]
    f=start(labels[j]+' 군집을 가린 경우    /    '+questions[j],
        f'학습에서 {e.held:,}명을 전부 제외했다. {eligible}인 {e.eligible:,}명 중 9월에 해당 변화가 나타난 고객은 {e.positives:,}명이었다.',idx)
    for q,x in enumerate([.032,.268,.504]):
        ax=axes(f,[x,.272,.221,.398])
        mark(ax,y!=j,'#A9B9CB',1.3,.55)
        title=['제외한 실제 고객','Type 1으로 커버한 고객','Type 2로 커버한 고객'][q]
        col=[gold,'#365FC8',teal][q]
        if q:
            mask=np.load(f'saved/covered{j}_type{q}.npy')
            covered=np.zeros(len(y),dtype=bool);covered[y==j]=mask
            mark(ax,(y==j)&~covered,'#EFA97E',1.5,.83)
            mark(ax,covered,col,2.6,.9)
            cap=f'{mask.sum():,}명  ({mask.mean():.1%})'
        else:
            mark(ax,y==j,gold,1.9,.75)
            cap=f'가린 고객 {e.held:,}명'
        txt(f,x+.11,.71,title,13,col,True,'center')
        txt(f,x+.11,.222,cap,12.6,col,True,'center')
    rect(f,.741,.2,.223,.55,bg)
    txt(f,.76,.704,'100명 중 찾은 인원',13,navy,True)
    for i,(item,b) in enumerate([('실측만',p.real),('+ 실측 재추출',p['repeat']),('+ Type 1',p.type1),('+ Type 2',p.type2)]):
        txt(f,.76,.63-.057*i,item,12,dim)
        txt(f,.945,.63-.057*i,str(b)+'명',13,teal if i==3 else navy,True,'right')
    txt(f,.76,.381,'추가 분석   /   Type 2',11,navy,True)
    txt(f,.76,.323,'같은 군집에 가까운 행만 추가',10.3,dim)
    txt(f,.945,.323,str(p.near)+'명',11.5,navy,True,'right')
    txt(f,.76,.264,'그 밖의 행을 같은 수만큼 추가',10.3,dim)
    txt(f,.945,.264,str(p.elsewhere)+'명',11.5,navy,True,'right')
    notes=['가운데는 과거 전액 납부 뒤 이월·연체가 집중됐지만, 9월에는 출발 조건이 같은 고객끼리 차이가 작았다. Type 2를 추가해도 49명으로 같았다.',
           'Type 2가 가린 군집을 더 넓게 복원했어도 한도 도달을 더 잘 예측하지 못했다. 한도 직전 고객의 다음 달 변화를 검증할 필요가 있다.',
           '8월 미사용 표시가 없는 대상자 708명은 모두 9월 청구액이 양수였다. 미사용 표시가 있는 고객만 다시 비교하면 실측 40명, Type 2 추가 43명이었다.',
           '실측보다 두 합성 방식이 4명을 더 찾았다. Type 2만의 추가 효과는 확인되지 않았다. 세 번의 개별 반복에서 차이는 각각 −1명, 0명, +4명이었다.',
           '이월 후 연체는 위쪽에도 해당해 왼쪽의 독립 과제로 채택하지 않았다. 왼쪽의 9월 발생 비율은 같은 조건의 다른 고객보다 낮았다.']
    footer(f,notes[j],'지도는 첫 반복의 실제 고객을 표시한다. 주황색은 가린 집단, 파랑·초록은 가까운 합성 이웃이 있는 고객이다. 오른쪽 아래 비교에만 가린 군집의 과거 특성을 사용했다.')
    return f
if __name__=='__main__' and Path('audit/hits.csv').exists():
    hits=read('hits');events=read('events');inter=read('intervals')
    with PdfPages(F/'Credit_Cluster_Tasks.pdf') as pdf:
        for i,fn in enumerate([map_page,checks,downstream]+[lambda j=j:detail(j,4+order.index(j)) for j in order]):
            f=fn()
            if i<3:write(f,['Credit_UMAP_Groups','Credit_UMAP_Validity','Credit_UMAP_Tasks'][i])
            elif i==3:f.savefig('saved/detail.png',dpi=80)
            pdf.savefig(f,dpi=145)
            plt.close(f)
