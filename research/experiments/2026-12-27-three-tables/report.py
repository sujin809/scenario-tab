"""Render the Korean review report using the inspected aggregate files."""
from plots import *
import fitz
from fontTools import subset
from io import BytesIO
W,H=1200,847.5
pdf=fitz.open()
def pdf_font(bold):
    chars=Path(__file__).read_text()+''.join(p.read_text() for p in RES.glob('*.csv'))
    f=TTFont(font(bold).get_file())
    opt=subset.Options()
    opt.retain_gids=True
    opt.layout_features=[]
    sel=subset.Subsetter(options=opt)
    sel.populate(text=chars)
    sel.subset(f)
    buf=BytesIO()
    f.save(buf)
    return fitz.Font(fontbuffer=buf.getvalue())
fnts=[pdf_font(b) for b in [False,True]]
DARK='#142840'; MUTE='#4A6176'; PALE='#F2F6FA'; ICE='#E6F4F1'
util=pd.read_csv(RES/'utility.csv')
arms=util.arm.unique()
matched=pd.read_csv(RES/'matched.csv')
main=stats[stats['rank']==1]
plans=pd.read_csv(RES/'scenarios.csv')
def color(s):return tuple(int(s[i:i+2],16)/255 for i in [1,3,5])
def rect(x,y,w,h,c):
    p.draw_rect((x,y,x+w,y+h),color=None,fill=color(c),width=0)
def text(x,y,s,sz=14,c=DARK,b=False,width=None,right=False):
    ft=fnts[int(b)]
    s=str(s)
    if width:sz=min(sz,sz*width/max(ft.text_length(s,fontsize=sz),1))
    if right:x-=ft.text_length(s,fontsize=sz)
    p.insert_text((x,y),s,fontname='krB' if b else 'kr',fontsize=sz,color=color(c))
def title(section,s,sub,foot):
    global p
    p=pdf.new_page(width=W,height=H)
    for i,f in enumerate(fnts):p.insert_font(fontname='krB' if i else 'kr',fontbuffer=f.buffer)
    text(48,37,'SJDS    /    '+section,13,TEAL,True)
    text(1152,37,'2026. 12. 27    ·    Adult   /   Credit   /   Shoppers',12,MUTE,right=True)
    text(47,90,s,28,DARK,True,1104)
    text(49,124,sub,14,MUTE,width=1100)
    rect(48,142,1104,1.8,DARK)
    rect(48,798,1104,1.5,LIGHT)
    text(48,822,foot,11.5,MUTE,width=1035)
    text(1152,822,str(len(pdf)).zfill(2),12,TEAL,True,right=True)

def table(y,headers,rows,widths,dy=32,left=1,accent=(),size=13,group=0):
    assert len(headers)==len(widths)
    widths=np.array(widths)*1104/sum(widths)
    for i,row in enumerate([headers]+rows):
        assert len(row)==len(widths)
        rect(48,y,1104,dy,DARK if not i else ('#F2F6FA' if i%2 else '#FFFFFF'))
        x=48
        if group and i>1 and (i-1)%group==0:rect(48,y,1104,1.2,'#ADC0D0')
        for j,(s,w) in enumerate(zip(row,widths)):
            if i and j in accent:rect(x,y+1,w,dy-1,ICE)
            text(x+8 if j<left else x+w-8,y+dy*.5+size*.35,s,size if i else size-.4,
                 '#FFFFFF' if not i else (TEAL if j in accent else DARK),
                 not i or j in accent,width=w-16,right=j>=left)
            x+=w
        y+=dy
    return y

def note(y,heading,lines):
    text(48,y,heading,17,TEAL,True)
    for j,line in enumerate(lines):
        text(49,y+28+j*23,line,14,DARK,width=1100)

def figure(name):
    page=pdf.new_page(width=W,height=H)
    page.insert_image(page.rect,filename=str(FIG/(name+'.png')))

def pc(x):return f'{x:.2%}'
def pct(x):return f'{x:.1%}'
def get(n,g,r=1):
    return stats[(stats.dataset==n)&(stats.fold==g)&(stats['rank']==r)].set_index('arm')
def aggregate(n):
    return main[main.dataset==n].groupby('arm').mean(numeric_only=True)

title('세 데이터셋 실험 보고서','시나리오를 반영한 합성표는 가려 둔 실제 집단을 얼마나 복원했나?',
      '관측된 관계에 근거해 새 집단을 제안하고 생성하는 연구다. 실제 집단을 통째로 가려서 가설의 타당성을 검증했다.',
      '기준 결과는 GPT가 평가 전에 고른 가설이다. Type 2는 생성 목표를 나타내며, 새 집단 발견의 성공을 뜻하지 않는다.')
for i,(big,sub,body) in enumerate([
 ('15 / 15','의도한 특성의 비율 상승','두 조건을 함께 만족한 행의 비율'),
 ('3 / 15','가린 집단 커버리지 상승','기존 집단 재현과 비교한 분할 수'),
 ('1 / 15','집단별 예측에서 단독 1위','상위 100명에서 세 비교군보다 +1명')]):
    x=48+i*372
    rect(x,170,360,132,ICE if i==0 else PALE)
    text(x+17,216,big,30,TEAL if not i else DARK,True)
    text(x+17,250,sub,17,DARK,True)
    text(x+17,279,body,13,MUTE)
note(351,'관측된 결과',['조건 충족률은 세 표 모두에서 높아졌다. 가린 실측 집단을 더 넓게 복원한 경우는 일부에 그쳤다.',
'Credit에서는 미사용·전액 납부 고객을 가렸을 때 개선이 컸다. 행동 조건을 맞추면 그 차이의 상당 부분이 줄었다.'])
rows=[]
for n in NAMES:
    a=aggregate(n)
    w=stats[(stats.dataset==n)&(stats.arm=='Type 2')].groupby('fold').coverage.max().mean()
    rows.append([n,*[pc(x) for x in a.coverage],pc(w),*[pc(x) for x in a.precision]])
table(452,['데이터셋','Type 1 커버리지','Type 2 사전 1순위','평가 후 최고 커버리지','Type 1 정밀도','Type 2 정밀도'],rows,[145,184,182,214,185,180],39,1,[2,5],14)
note(660,'비교의 범위',['다섯 집단을 한 번씩 가리고, 매번 남은 네 집단에서 가설 3개를 제안했다. 방법별 3,000행씩 세 번 생성했다.',
'평가 후 최고는 정답을 본 뒤 세 가설 중 커버리지가 가장 높은 것을 고른 수치다. 사전 선택 성능으로 인용할 수 없다.',
'희소 집단을 더 뽑아도 만들 수 있는 효과와 새로운 집단의 형성을 구분해야 한다. 현재 자료로 신규성이나 일관된 예측 이득을 입증하지 못했다.'])
title('실험 1    /    기존 분포 재현','기본 생성기의 성능을 기존 합성 방법과 비교했다',
      '기존 벤치마크와 동일한 학습·평가표에서 Adaptive DAG를 다시 실행했다. 각 방법의 합성표는 10,000행이다.',
      'GReaT*는 미세조정 없이 제한 디코딩을 쓴 과거 변형이다. 각 표에서 좋은 방향은 Pair TVD 0, C2ST 0.5, AUC와 F1 1에 가까운 쪽이다.')
rows=[]
for a in bench.itertuples():
    rows.append([a.dataset,a.method,'재실행' if a.source=='rerun' else '기존 기록',f'{a.eval_n:,}',*[f'{v:.4f}' for v in [a.pair,a.c2st,a.auc,a.f1]]])
table(157,['데이터셋','생성 방법','근거','실측 평가 수','Pair TVD ↓','C2ST → 0.5','AUC ↑','F1 ↑'],rows,[132,256,118,110,130,130,110,100],23.4,3,[],12.5)
for i,row in enumerate(rows):
    if row[1]=='Adaptive DAG':rect(48,157+(i+1)*23.4,4,23.4,TEAL)
text(49,749,'세 표 모두 Adaptive DAG의 Pair TVD가 가장 낮았다. Credit에서는 S8의 AUC와 Method C의 F1이 더 높았다.',14,TEAL,True)
text(49,776,'C2ST는 ExtraTrees 3겹 판별 AUC다. AUC와 F1은 합성표로 로지스틱 회귀를 학습해 실제 평가표에서 계산했다.',13,MUTE)
figure('Type1_UMAP')
figure('Real_groups')
title('실험 2    /    집단 복원','가린 집단마다 1순위 가설을 Type 1과 비교했다',
      '각 줄은 실측 집단 하나를 통째로 제외한 경우다. 가설 이름은 합성할 때 더 자주 나타나도록 조정한 조건을 뜻한다.',
      '커버리지와 정밀도는 원특성 공간 기준이다. 0에 가까운 작은 차이는 반올림과 생성 변동의 영향을 받는다. 수치는 세 번의 평균이다.')
rows=[]
for r in split.itertuples():
    a=get(r.dataset,r.fold)
    s=a.loc['Type 2','scenario']
    rows.append([r.dataset,r.group,s,*[pc(x) for x in a.coverage],*[pc(x) for x in a.precision]])
table(161,['데이터셋','가린 실제 집단','사전 1순위의 시나리오','기존 커버리지','가설 커버리지','기존 정밀도','가설 정밀도'],rows,[98,246,302,117,117,109,109],31,3,[4,6],12,5)
note(695,'무엇을 세었나?',['커버리지는 가까운 합성 이웃이 있는 실제 구성원의 비율이다. 정밀도는 가린 집단에 속할 만큼 가까운 합성 행의 비율이다.',
'가린 고객과 가까운 행이 소수여도 여러 고객을 동시에 덮을 수 있다. 그래서 커버리지와 정밀도를 함께 본다.'])
for n in NAMES:figure(n+'_UMAP')
title('실험 2    /    신규성·분포·다양성','조건을 구현한 결과와 집단을 복원한 결과를 나눠 보았다',
      '각 데이터셋 다섯 분할의 단순 평균이다. Type 2는 사전 1순위, Type 1은 동일한 가설 조건으로 평가한 기본 생성표다.',
      '조건부 TVD는 같은 조건에서 학습표와 비교한 미지정 열별 차이다. 표본 크기에 민감하다. 실제 집단의 존재나 부재를 판정하는 값으로 쓰지 않았다.')
rows=[]
for n in NAMES:
    for arm,row in aggregate(n).iterrows():
        rows.append([n,arm,pct(row.event),pct(row.response),pc(row.focused),f'{row.pair_tvd:.4f}',pct(row['unique']),f'{row.conditional_tvd:.4f}'])
table(160,['표','생성','조건 충족률','조건부 행동률','충족 행 커버리지','미지정 쌍 TVD ↓','고유 특성 비율','조건부 TVD'],rows,[120,95,124,144,168,160,148,135],31,2,[2,4],13,2)
note(414,'45개 가설 모두 학습표에 이미 등장한 조건을 사용했다',['세 표에서 해당 조건을 함께 만족한 학습 사례는 최소 393행이었다. 가설은 관측된 관계의 강도가 달라지는 상황으로 제한했다.',
'직접 지정하지 않은 사건 하나를 정해 같은 조건 구성에서 Type 1과 비교했다. 45회 검정을 보정한 뒤 1순위 15개에서 차이가 확인된 경우는 0개였다.'])
rows=[]
for n in NAMES:
    t=matched[(matched.dataset==n)&(matched['rank']==1)].groupby('arm').mean(numeric_only=True)
    rows.append([n,f'{t.matched.iloc[0]:,.0f}',*[pc(v) for v in t.coverage],*[pc(v) for v in t.precision]])
table(495,['사후 점검','맞춘 평균 행 수','Type 1 커버리지','Type 2 커버리지','Type 1 정밀도','Type 2 정밀도'],rows,[150,165,195,195,180,180],33,1,[3,5],13)
note(682,'비중 효과를 확인한 방법',['두 생성표에서 같은 조건을 만족한 행을 같은 수만큼 비복원 추출했다. Credit은 초기 상태와 전이 기회 및 발생 횟수까지 맞췄다.',
'각 반복에서 10번 추출했다. 공통으로 비교 가능한 행만 남아 전체 표보다 작다. 두 표의 차이가 줄어든 정도를 인과 효과로 해석할 수 없다.'])
title('실험 2    /    Credit 상세 사례','미사용·전액 납부가 잦은 고객 6,679명을 가렸을 때',
      '나머지 23,321명의 4~8월 집계로 제안했다. 1순위 가설은 미사용 표시가 다음 달에도 이어지는 고객이 더 많아지는 상황이었다.',
      '조건 충족은 4~8월 사이 해당 전이가 한 번 이상 있는 경우다. 정밀도의 분모는 전체 생성 행이다. 2순위와 3순위는 사후 해석용이다.')
rows=[]
for i in range(4):
    a=get('Credit',2,max(i,1)).loc['Type 2' if i else 'Type 1']
    rows.append([f'{i}순위' if i else 'Type 1',a.scenario if i else '기존 집단 재현',pct(a.event),pc(a.coverage),pc(a.precision),pc(a.focused),f'{a.pair_tvd:.4f}'])
table(165,['사전 순위','생성 조건','충족률','커버리지','정밀도','충족 행 커버리지','미지정 쌍 TVD'],rows,[112,315,112,130,130,158,150],40,2,[3,4],14)
note(411,'가린 집단에 가까운 합성 이웃을 얻은 고객은 평균 516명에서 1,360명으로 늘었다.',
     ['1순위의 커버리지는 7.72%에서 20.36%로 증가했다. 합성 행 3,000개 중 가린 집단에 가까운 행은 평균 132개였다.',
      '실제로 가린 고객의 61.3%에서 미사용이 연속으로 나타났다. 이 전이를 포함한 합성 행은 Type 1에서 3.6%, 1순위에서 15.0%였다.'])
for j,(label,a,b) in enumerate([('전체 표 · 각 3,000행',.077207,.203623),('조건과 행 수를 맞춘 표 · 평균 2,636행',.073808,.096242)]):
    y=530+j*65
    text(49,y+15,label,14,DARK,True)
    for k,(c,v) in enumerate([(BLUE,a),(TEAL,b)]):
        rect(385,y+k*21,2580*v,14,c)
        text(397+2580*v,y+12+k*21,pc(v),13,c,True)
text(49,676,'파랑은 Type 1, 청록은 사전 1순위다. 조건별 행 수를 맞춘 뒤의 차이는 2.24%p였다.',14,SECOND)
note(727,'복원 범위의 확대가 이 집단의 예측 이득으로 이어졌을까?',
     ['8월 청구액이 0 이하인 고객의 9월 양수 청구 전환을 예측한 결과, 네 방법 모두 상위 100명 중 100명을 맞혔다. 이 지표는 개선 여지가 없었다.'])
title('실험 3    /    집단별 과제','집단별 예측에서 상위 100명 중 실제 해당자는 몇 명이었나?',
      '실측 학습표에 같은 수의 과제 적격 행을 추가했다. Adult와 Shoppers는 해당 하위집단의 고소득·구매, Credit은 9월 행동을 예측했다.',
      '구간은 평가 행을 2,000번 짝지어 재표집한 Type 2와 Type 1의 차이다. 학습·집단분할·다중비교의 불확실성은 포함하지 않는다.')
rows=[]
for s in split.itertuples():
    u=util[(util.dataset==s.dataset)&(util.fold==s.fold)&(util.scope=='집단별')].set_index('arm')
    t=u.loc[arms[3]]
    rows.append([s.dataset,s.group,t.task,f'{t.eligible:,}',*[int(u.loc[k,'hits']) for k in arms[:4]],f'{t.type1_lo:+.1f} ~ {t.type1_hi:+.1f}'])
table(163,['표','가린 실제 집단','과제','평가 수','실측만','재추출','Type 1','Type 2','차이 95% 구간'],rows,[91,217,265,82,73,72,72,72,122],31,3,[7],12,5)
note(693,'Type 2 사전 1순위가 세 비교 방법을 모두 앞선 경우는 15개 중 한 개였다.',
     ['미혼 중심 집단에서 39명에서 40명으로 늘었다. Type 1 대비 차이의 95% 구간은 −3명에서 +5명이다.',
      '연체가 반복된 집단에서는 Type 1의 20명에서 14명으로 감소했다. 저사용·이월 집단의 같은 과제는 기존 연구처럼 참고로 남겼다.'])
title('실험 3    /    전체·집단별 예측','집단별로 계산한 예측 성능의 평균',
      '전체 과제는 가린 집단 전원을 대상으로 한다. 집단별 과제는 적격 행으로 학습과 평가를 제한한다. 셀마다 AUC와 상위 100명 중 실제 양성 수를 표시했다.',
      '각 방법의 세 반복 예측 확률을 먼저 평균한 후 순위를 계산했다. 상위 100명의 적중 수는 양성 비율이 다른 데이터셋 사이의 비교에 적합하지 않다.')
rows=[]
for scope in ['전체','집단별']:
    for n in NAMES:
        u=util[(util.dataset==n)&(util.scope==scope)].groupby('arm')[['auc','hits']].mean()
        rows.append([scope,n,*[f'{u.loc[k,"auc"]:.4f}   /   {u.loc[k,"hits"]:.1f}명' for k in arms[:4]]])
table(170,['과제','데이터셋','실측만','실측 복원추출 추가','Type 1 추가','Type 2 사전 1순위 추가'],rows,[116,140,184,210,194,230],38,2,[5],14,3)
note(486,'예측 과제와 비교 방법',['전체 과제는 Adult 연소득 5만 달러 초과, Credit 다음 달 채무불이행, Shoppers 구매 여부다. 전체 과제에서는 방법마다 3,000행을 추가했다.',
'집단별 과제에서는 각 반복에서 모든 합성 방법이 제공 가능한 가장 작은 적격 행 수로 맞췄다. 추가 가능한 행 수가 적은 과제도 있다.',
'전체와 집단별 결과는 달라질 수 있다. 예를 들어 연체 반복 집단의 채무불이행과 8월 이월 뒤의 9월 연체는 서로 다른 사건이다.'])
note(640,'해석의 한계',['관측 변수를 바탕으로 고른 다섯 집단은 평가 설계다. 데이터에 정확히 다섯 개의 자연 집단이 있다는 의미는 아니다.',
'생성기의 선호 강도는 오즈 4배로 고정했다. 사전에 정의한 행동 목록과 제한된 후보 수, 단일 LLM 응답의 영향을 따로 추정하지 않았다.',
'실측표의 새로운 부분 분포를 자율적으로 발견하고, 그 집단에 맞는 예측을 일관되게 개선할 수 있는지는 추가 검증이 필요하다.'])
pdf.set_metadata({'title':'SJDS | 세 데이터셋의 집단 가림 실험','author':'SJDS'})

pdf.save(STUDY/'SJDS_results.pdf',deflate=True,garbage=4)
print('pages',len(pdf))
