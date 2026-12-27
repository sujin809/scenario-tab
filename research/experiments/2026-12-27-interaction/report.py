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
primary=pd.read_csv(RES/'primary.csv')
pred=pd.read_csv(RES/'utility_primary.csv')
target=pd.read_csv(RES/'target.csv')
group=primary.groupby('dataset').mean(numeric_only=True)
basefoot='사전 1순위  ·  각 표에서 한 집단씩 가린 5개 분할의 단순평균  ·  분할당 3개 생성 시드  ·  1회 3,000행'
title('연구 결과    /    새 집단의 근거','학습표에 없던 집단을 어디까지 복원했나?',
      'Adult와 Shoppers에서는 가린 집단의 일부를 더 넓게 복원했다. Credit에서는 첫 제안과 일치하는 실측 고객이 없었다.',basefoot)
for j,(num,label,detail) in enumerate([('8 / 13','가린 실측에서 조건 확인','학습에서 미관측인 첫 제안 기준'),('7 / 8','같은 조건의 실측을 더 넓게 복원','해당 실측이 있던 8개 분할 기준'),('2 / 15','예측에서 세 비교군 모두 상회','두 경우 모두 상위 100명에서 1명 차이')]):
    x=48+j*373
    rect(x,171,358,129,ICE if j==0 else PALE)
    text(x+16,219,num,34,TEAL,True)
    text(x+16,254,label,16,DARK,True)
    text(x+16,280,detail,13,MUTE)
rows=[]
for n,r in group.iterrows():
    rows.append([n,*[pc(r[k]) for k in ['baseline_coverage','previous_coverage','coverage','baseline_precision','previous_precision','precision']]])
table(331,['표','기본 커버리지','이전 커버리지','개선안 커버리지','기본 정밀도','이전 정밀도','개선안 정밀도'],rows,[130,146,146,166,140,140,150],40,1,[3,6],14)
note(545,'관측 범위와 생성 능력을 구분했다',[
    '첫 제안 15개 중 2개는 이미 학습표에 있었다. 나머지 13개 중 8개는 가린 실측에 있었고, 5개는 실측 전체에서도 관찰되지 않았다.',
    '가린 실측에서 확인된 8가지 조건은 기본 DAG도 세 번 중 한 번 이상 생성했다. 개선안만 발견한 집단이라고 단정할 수 없다.'])
note(670,'성과를 해석하는 기준',[
    '기본은 Type 1, 이전은 조건의 오즈를 4배로 높인 방식, 개선안은 세 사건의 쌍별 빈도를 유지한 방식이다. 이후 개선안은 Type 2로 표기한다.',
    '전체 커버리지가 오른 분할은 이전 3개에서 11개로 늘었다. 조건을 만족하는 부분집단 자체를 복원했는지는 따로 검사했다.'])

title('방법    /    Scenario Generation & Specification','관측한 두 조건의 관계로 세 번째 행동을 제안한다',
    '사례는 Shoppers에서 계정 페이지를 이용하는 재방문 집단을 가린 경우다. 실제 가린 집단은 제안과 행 생성을 마친 뒤에만 확인했다.',
    '최대 엔트로피 기대수는 비교 기준이다. 기록상 불가능한 관계나 누락도 부족분을 만들 수 있다. 이 실험은 인과 효과를 추정하지 않는다.')
for j,(header,lines) in enumerate([
    ('1   학습표에서 근거 찾기',['재방문, 정보 페이지 미방문, 계정 페이지 방문이 동시에 기록된 세션은 8,924건 중 0건이었다.',
                     '세 조건을 둘씩 묶은 빈도를 모두 유지하면 최대 엔트로피 모형은 동시 충족을 약 40.7건으로 예상했다. 두 학습 절반에서도 모두 부족했다.']),
    ('2   시나리오 제안',['GPT가 학습 집계만 보고 위 세 조건을 첫 가설로 제시했다. 후보는 분할별로 세 개씩 제안받고 순위를 고정했다.',
                     '추가 예측은 상품 체류시간이 학습 중앙값보다 긴 세션이 더 많을지다. 이 답을 생성기에 강제하지 않았다.']),
    ('3   행을 바꾸는 규칙',['학습표의 부족분을 3천 행으로 환산하면 약 14건이다. 기존 합성표에서 앞 두 조건은 유지하고 계정 페이지 열람 수를 서로 맞바꿨다.',
                     '다른 세 상태도 같은 수만큼 늘고 네 상태는 감소한다. 바뀐 행의 후속 변수를 Adaptive DAG로 다시 생성했다.']),
    ('4   가린 표에서 확인',['실측 3,406건이 모두 세 조건을 충족했다. 첫 반복에서 기본은 0건을 복원했고 개선안은 68건을 복원했다. 세 번 평균은 1.3건과 62.7건이다.',
                     '전체 커버리지는 0.04%에서 1.84%로 올랐다. 이 집단의 구매자 예측에서는 상위 100명 중 적중 수가 49명에서 48명으로 줄었다.'])]):
    y=180+150*j
    rect(48,y,1104,129,PALE if j%2==0 else ICE)
    text(66,y+34,header,18,TEAL,True)
    for l,line in enumerate(lines):text(67,y+69+l*29,line,14,DARK,width=1066)

title('실험 1    /    기존 분포 재현','기본 생성기의 분포와 예측 성능',
    'Ours는 Adaptive DAG다. 기존 비교에 쓰인 합성표 1만 행 기준 결과를 재사용했다. C2ST는 0.5에 가까울수록 판별이 어렵다.',
    '기존의 수치 범위 제외 분할과 카드별 할당, 분포 보정, 타깃 포함 평가를 유지했다. Shoppers에는 이 비교에서만 PageValues가 포함된다.')
rows=[[r.dataset,r.method,f'{r.eval_n:,}',*[f'{v:.4f}' for v in [r.pair,r.c2st,r.auc,r.f1]]] for r in bench.itertuples()]
table(170,['표','방법','평가 행 수','Pairwise TVD ↓','C2ST → 0.5','AUC ↑','F1 ↑'],rows,[160,170,133,180,145,140,125],37,2,(),14,4)
note(705,'비교 범위',['시나리오만 수정해 기본 생성기와 비교군을 다시 학습하지 않았다. 표에 포함된 세 외부 방법과의 비교이며 최신 문헌 전체의 순위를 뜻하지 않는다.',
                     '다음 실험은 군집 전체를 제외하는 다른 과제다. 기본 생성기의 수치를 가려 둔 실측 집단에서의 성능으로 해석할 수 없다.'])
figure('Type1_UMAP')
figure('Real_groups')

title('실험 2    /    전체 복원','어떤 집단에서 커버리지가 달라졌나?',
    '새로 커버한 수와 놓친 수는 같은 기본 합성표 대비 변화다. 세 반복의 평균이므로 소수점이 생긴다. 이전 방식은 각 분할의 당시 사전 1순위다.',basefoot)
rows=[]
for r in primary.itertuples():
    rows.append([r.dataset,r.group,pc(r.baseline_coverage),pc(r.previous_coverage),pc(r.coverage),
                 f'{r.gained:.1f}',f'{r.lost:.1f}',f'{r.net:+.1f}',pc(r.precision)])
table(164,['표','가린 실측 집단','기본','이전','개선안','새로 커버','놓침','순증','정밀도'],rows,[116,278,94,93,102,104,85,84,100],34,2,[4,7],13,5)
text(49,745,'원특성에서 최근접 실측 15명 중 8명 이상이 가린 집단에 속해야 한다. 각 가린 행의 같은 집단 내 다섯 번째 이웃 거리 안에 그런 합성 행이 있으면 복원으로 센다.',13,MUTE,width=1100)
text(49,771,'정밀도는 집단 소속을 만족하고 가장 가까운 가린 실측의 해당 반경 안에 있는 합성 행의 비율이다. 미혼 중심 집단은 반올림 전 평균 0.7명 차이다.',13,MUTE,width=1100)

title('실험 2    /    조건까지 일치하는 복원','제안한 조건을 실제로 만족하는 사람을 복원했나?',
    '학습과 가린 실측에서 세 조건을 모두 만족한 수를 표시했다. 오른쪽은 두 표에서 같은 조건과 거리 검사를 모두 통과해 복원한 실측 수다.',
    '조건까지 일치하는 복원은 결과를 해석하기 위해 추가한 탐색이다. 기본과 개선안의 합성 수 및 실측 복원 수는 세 번의 평균이다.')
rows=[]
for _,r in primary.iterrows():
    t=target[(target.dataset==r.dataset)&(target.fold==r.fold)].groupby('arm').hits.mean()
    rows.append([r.dataset,r.scenario,f'{r.train_count:,.0f}',f'{r.held_count:,.0f}',f'{r.baseline_count:.1f}',f'{r["count"]:.1f}',
                 *[f'{t[k]:.1f}' if r.held_count else '해당자 없음' for k in ('Type 1','Type 2')]])
table(164,['표','사전 1순위로 제안한 조건','학습','가린 실측','기본 합성','개선안 합성','기본 복원','개선안 복원'],rows,[99,387,64,100,99,107,107,115],34,2,[3,7],12.8,5)
text(49,744,'Credit에서 연체와 이월을 번갈아 보이는 패턴 등은 전체 실측에 없었다. 다른 행을 바꿔 얻은 전체 커버리지 상승을 이 고객의 복원으로 셀 수 없다.',13,MUTE,width=1100)
text(49,771,'가린 실측에서 세 조건을 충족한 사람이 있는 10개 분할 중, 직접 지정하지 않은 추가 행동의 방향까지 맞춘 경우는 5개였다.',13,MUTE,width=1100)

for n in NAMES:
    figure(n+'_UMAP')
    figure(n+'_changes')

title('실험 2    /    신규성·유사성·다양성','같은 조건의 행 수까지 맞추면 얼마나 남나?',
      '세 사건의 모든 쌍별 빈도는 처음부터 같다. 이번에는 세 사건을 동시에 충족하는 경우까지 포함해 여덟 가지 상태별 수를 맞췄다.',
      '조건을 맞춘 표는 공통으로 남길 수 있는 행만 사용한다. 전체 결합분포에 대한 모든 재가중 모형을 검증한 결과는 아니다.')
rows=[]
for n,r in group.iterrows():
    rows.append([n,f'{r.matched_matched:,.1f}',*[pc(r[k]) for k in ['baseline_coverage','coverage','baseline_matched_coverage','matched_coverage','baseline_matched_precision','matched_precision']]])
table(172,['표','공통 행 수','기본 원래','개선안 원래','기본 맞춘 후','개선안 맞춘 후','맞춘 정밀도 기본','맞춘 정밀도 개선안'],rows,
    [119,119,112,128,135,149,157,175],39,1,[5,7],13)
note(373,'평균 커버리지 차이가 0.69%p에서 0.06%p로 줄었다',[
    '15개 분할의 평균은 8.61%에서 9.30%로 올랐다. 같은 상태 수로 맞추면 8.45%와 8.51%였다. 교환 가능한 행이 적어 한 번에 평균 77.7행만 바뀌었다.',
    '공통 영역 밖의 새 행도 비교에서 빠진다. 이 차이만으로 새 조건부 관계가 생겼는지, 비중 조절로 충분한지 판정할 수 없다.'])
rows=[]
for n,r in group.iterrows():
    rows.append([n,f'{r.baseline_pair_tvd:.5f}',f'{r.pair_tvd:.5f}',pc(r.baseline_unique),pc(r['unique']),f'{r.baseline_distance:.3f}',f'{r.distance:.3f}',f'{r.real_distance:.3f}'])
table(485,['표','기본 쌍 TVD','개선안 쌍 TVD','기본 고유 비율','개선안 고유 비율','기본 거리','개선안 거리','가린 집단 거리'],rows,
      [120,139,155,152,159,112,129,144],37,1,[2,4],13)
note(685,'지정하지 않은 열과 집단 내 차이',[
    '세 열과 정답 등을 제외한 변수 쌍의 분포 차이는 거의 그대로다. 표 전체의 특성 고유 비율과 두 행 사이의 평균 거리도 큰 변화가 없었다.',
    '이는 전체 합성표 기준이다. 실제 조건에 맞는 행만의 고유 개수와 거리는 결과표의 다섯 번째 시트에 담았다.'])

title('실험 3    /    집단별 예측','가린 집단의 예측에 도움이 됐나?',
    '예측 점수가 높은 100명 중 실제 양성 수다. 실측만 학습한 경우와 같은 수를 추가한 네 방법을 비교했다. 마지막 열은 개선안에서 기본을 뺀 95% 구간이다.',
    '모델과 분할을 고정하고 평가 대상만 2천 번 짝지어 재표집했다. 모델 재학습·군집 불확실성과 여러 과제를 동시에 비교한 영향은 반영하지 않았다.')
rows=[]
for r in pred[pred.scope.eq('집단별')].itertuples():
    rows.append([r.dataset,r.group,r.task,r.real,r.resample,r.type1,r.old,r.hits,f'[{r.type1_lo:.0f}, {r.type1_hi:.0f}]'])
table(165,['표','가린 실측 집단','예측 과제','실측만','재추출','기본','이전','개선안','기본 대비'],rows,[98,220,300,72,78,68,68,78,94],34,3,[7],12.7,5)
text(48,743,'이탈률이 높은 재방문 집단과 신규 방문 중심 집단에서 세 비교군을 각각 한 명 앞섰다. 기본 대비 구간은 두 사례 모두 0을 포함했다.',13,DARK,width=1100)
text(48,769,'가린 집단과 같은 조건의 실측을 더 많이 복원했더라도 구매자가 더 잘 구분되지는 않았다. 세 비교군은 실측만, 실측 재추출 추가, 기본 합성 추가다.',13,MUTE,width=1100)

title('실험 3    /    해석과 다음 검증','평균 예측 성능과 남은 연구 질문',
      '각 칸은 AUC와 상위 100명의 평균 적중 수다. 전체 과제는 연소득 5만 달러 초과, 다음 달 채무불이행, 구매 여부다.',
      '계산 근거는 결과표 12개 시트와 실험 폴더에 있다. 사용한 LLM의 가설, 통계 생성기, UMAP 분할 하나의 효과를 각각 분리하지 않았다.')
rows=[]
for scope in ['전체','집단별']:
    for n in NAMES:
        u=util[(util.dataset==n)&(util.scope==scope)].groupby('arm')[['auc','hits']].mean()
        rows.append([scope,n,*[f'{u.loc[k,"auc"]:.4f}   /   {u.loc[k,"hits"]:.1f}명' for k in list(arms[:3])+[arms[-1],arms[3]]]])
table(170,['과제','표','실측만','실측 재추출 추가','기본 추가','이전 추가','개선안 추가'],rows,[96,127,172,180,176,176,176],37,2,[6],13.5,3)
note(478,'실험에서 확인한 한계',[
    'Adult의 일부 과제는 이미 100명을 모두 맞혔다. 추가 행 수는 집단별로 다르다. 같은 시드와 과제에서는 모든 추가 방법의 수를 맞췄다.',
    '5개 군집은 검증을 위한 설정이다. 분할은 서로 학습 자료가 겹치고, 같은 데이터에서 이미 이전 방법을 평가했다. 외부 검증 결과는 아니다.',
    '가설은 정해 둔 사건 목록과 한 번의 GPT 응답에 의존한다. 설명 문장이 세부 조건을 잘못 요약할 수 있어 구현과 채점에는 사건 조건을 썼다.'])
note(645,'다음 검증에서 바꿀 부분',[
    '같은 전이가 여러 시점에서 계속 비면 기록 규칙과 가능한 상태 전이를 먼저 검사한다. 근거가 부족하면 제안을 보류하는 선택지도 둔다.',
    '가설을 채택하기 전에 함께 달라져야 할 추가 행동을 정한다. 같은 조건의 행 수를 맞춘 뒤에도 이 행동과 미지정 관계를 복원하는지 검증한다.',
    '새 집단의 발견을 주장하려면 기본 생성기가 드물게 만들던 사례와의 차이, 독립 실측에서의 재현, 해당 집단의 예측 이득을 더 확인해야 한다.'])
pdf.set_metadata({'title':'SJDS | 학습에서 가린 집단의 복원과 예측','author':'SJDS'})
pdf.save(STUDY/'SJDS_results.pdf',deflate=True,garbage=4)
print('pages',len(pdf))
