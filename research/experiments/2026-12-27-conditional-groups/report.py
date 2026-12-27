"""Render the Korean review report using the inspected aggregate files."""
from maps import *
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
def read(stem):return pd.read_csv(RES/(stem+'.csv'))
a=read('primary')
tasks=read('utility_primary')
q=tasks.query('scope=="집단별"')
sep=read('separation')
g=a.groupby('dataset').mean(numeric_only=True)
base=a.query('train_hits==0 and held_hits>0')
no=a.query('train_hits==0 and held_hits==0')
conv=sep.groupby('comparison').mean(numeric_only=True)
def better(x,y):return int((x>y+1.e-9).sum())
def num(v):return f'{v:,.1f}' if pd.notna(v) else '—'
def percent(v):return f'{v:.1%}' if pd.notna(v) else '—'
def tv(v):return f'{v:.3f}' if pd.notna(v) else '—'
def cards(labels):
    for j,(n,heading,sub) in enumerate(labels):
        x=48+j*373
        rect(x,171,358,129,ICE if j==0 else PALE)
        text(x+16,219,n,32,TEAL,True,width=319)
        text(x+16,254,heading,16,DARK,True,width=319)
        text(x+16,280,sub,13,MUTE,width=319)
mainfoot='Adult · Credit · Shoppers   /   각 데이터셋에서 5개 집단을 하나씩 가렸다. 각 분할의 첫 제안이 주결과다. 시드 101 · 202 · 303에서 각각 3,000행을 생성했다.'
title('연구 결과    /    시나리오별 집단 생성','Type 2는 기본 생성기가 놓친 집단을 만들었나?',
      '이번에는 3,000행 전부가 제안한 집단에 속한다. 지도의 분리, 조건의 신규성, 가린 집단의 복원과 예측을 따로 확인했다.',mainfoot)
cards([('15 / 15','기본 생성기에서도 관측한 조건','분할별 Type 1 총 99,000행에서 확인'),
       (f'{len(base)} / 10','학습에 없고 가린 실측에서 확인','학습에서 처음 본 적 없는 첫 제안 10개 중'),
       (f'{q.win_all.sum()} / 15','집단별 예측에서 네 비교군 상회','예측 상위 100명 중 실제 양성 수 기준')])
rows=[]
for n,r in g.iterrows():
    rows.append([n,*[pc(r[k]) for k in ['basic_coverage','last_coverage','resample_coverage','coverage','basic_precision','precision']]])
table(335,['표','Type 1','직전 Type 2','조건 일치 재추출','이번 Type 2','Type 1 정밀도','Type 2 정밀도'],rows,[134,135,144,173,153,161,158],40,1,[4,6],14)
note(546,'왼쪽 네 수치는 가린 집단 전체의 커버리지다',[
    '한 조건에 집중하면 그 부분집단을 더 넓게 덮어도 나머지는 놓칠 수 있다. 직전 실험에서는 기본 합성표의 평균 77.7행만 바꿨다.',
    '이번에는 조건과 표본 구성이 모두 달라졌다. 직전과의 차이가 어떤 한 단계의 효과인지 이 비교로 분리하지는 못한다.'])
note(675,'새 집단이라는 주장에는 더 강한 근거가 필요하다',[
    '학습에서 보지 못했던 조건도 기본 생성기가 드물게 만들었다. 반복 추출, 같은 수의 비복원 추출, 더 큰 기본 표본을 차례로 대조했다.',
    'Type 2만 도달한 실측 이웃도 유한한 표본에서의 차이다. 기본 생성기가 해당 부분 분포에 확률을 전혀 주지 않는다는 증명은 아니다.'])

title('핵심 진단    /    희소 집단과 신규성','같은 조건의 Type 1과 어느 정도 차이가 났나?',
      '사전에 고른 조건이 학습에 없고 가린 실측에 있던 10개 분할만 비교했다. 분할마다 같은 가중치를 적용했다.',
      '추가 Type 1은 독립적으로 9만 행을 생성했다. 재추출은 해당하는 행을 반복 추출하고, 비복원 비교는 같은 원본 행 번호를 한 번만 썼다.')
cards([('0 / 10','기본 생성기의 표본에서도 없던 조건','기본 총 9만 9천 행에서 같은 조건을 확인'),
       ('9 / 10','3천 행에서 조건 일치 복원율 상승','조건 일치 Type 1 복원추출 대비'),
       ('4 / 10','같은 수에서 복원율과 쌍 TVD 모두 개선','조건을 만족한 실측에 한정한 탐색 결과')])
table(326,['비교 범위','측정값','조건을 맞춘 Type 1','이번 Type 2'],[
    ['방법마다 3,000행','조건 일치 실측 복원율 ↑',pc(base.resample_target_coverage.mean()),pc(base.target_coverage.mean())],
    ['실제 표본 수 일치','조건 일치 실측 복원율 ↑',pc(base.equal_basic_target_coverage.mean()),pc(base.equal_target_coverage.mean())],
    ['실제 표본 수 일치','미지정 변수의 쌍 TVD ↓',tv(base.equal_basic_target_pair.mean()),tv(base.equal_target_pair.mean())],
    ['방법마다 3,000행','추가 행동 비율의 평균 절대 오차 ↓',pc(base.resample_absolute_error.mean()),pc(base.absolute_error.mean())]
], [245,383,258,218],39,2,[3],14)
note(570,'같은 조건을 충족하는 사례를 많이 만드는 데 강점이 있었다',[
    '조건이 일치하는 기본 표본을 반복해 3천 행으로 늘려도 새 이웃이 생기지는 않는다. 이번 방법은 조건에 맞는 다른 행을 계속 생성할 수 있었다.',
    '비교할 수 있는 원본 표본 수를 맞추면 복원율이 비슷했다. 미지정 변수의 관계까지 기본 방식보다 일관되게 더 가깝게 만들지는 못했다.'])
note(692,'열 개의 조건 중 실제 희소성을 보여 주는 예',[
    '6월 전액 납부, 7월 미사용, 5월 청구액 0인 경우는 학습 0명, 추가 Type 1 9만 명 중 8명, 가린 실측 79명이었다.',
    '기본 합성표에 한 번이라도 나타났다는 사실과 실제 고객의 다양한 특성을 충분히 복원했다는 주장은 다르다.'])

title('방법    /    제안에서 검증까지','한 시나리오에 해당하는 집단 전체를 생성했다',
    '학습표의 통계만으로 시나리오를 고정하고, 실측 집단의 정보와 정답은 평가할 때에만 확인했다.',
    '가설 제안은 GPT-4.1-mini를 학습표별로 한 번씩 호출했다. 45개 가설을 저장했고 2·3순위는 탐색 결과로 구분했다.')
for j,(header,lines) in enumerate([
    ('1   서로 다른 두 학습 절반에서 같은 관계가 부족한지 검사',['세 조건이 함께 나타나는 수를 두 조건씩의 빈도에서 추정한 최대 엔트로피 기대수와 비교했다. 정확히 두 조건만 맞는 사례가 매 절반마다 충분해야 한다.',
        'Credit은 같은 간격의 다른 달에 미관측 패턴이 나타난 적이 있는지도 검사했다. 월별 상태와 청구액을 함께 사용했다.']),
    ('2   집단 가설과 추가 행동 두 가지를 사전에 확정',['GPT가 후보 중 세 가지를 순서대로 골랐다. 가설마다 틀릴 수 있는 이유와 직접 조작하지 않을 두 행동의 방향을 남겼다.',
        '추가 행동은 자본이득과 자본손실, 8월 무납부와 양수 청구, 상품 체류시간과 종료율로 각각 정했다.']),
    ('3   세 부분집단의 관계를 Adaptive DAG로 결합',['세 조건 중 정확히 두 조건씩만 맞는 세 집단에서 노드별 분포를 학습했다. 어떤 집단의 관계를 얼마나 반영할지 학습표 내부에서 선택했다.',
        '세 조건은 모두 충족하도록 하고 다른 변수는 조건부로 생성했다. 정답은 따로 학습한 모형에서 뽑았다. 조건 위반과 미관측 연속 납부 전이를 걸렀다.']),
    ('4   같은 조건의 Type 1으로도 설명할 수 있는지 검사',['기본 합성 9천 행과 독립적인 추가 표본 9만 행에서 같은 조건을 셌다. 추가 표본의 해당 행을 반복 추출해 3천 행으로 맞춘 대조군을 만들었다.',
        '원본 표본 수의 차이를 줄이기 위해 양쪽에서 같은 수를 비복원 추출하는 비교도 진행했다. 가린 실측의 조건과 이웃, 예측 결과를 각각 평가했다.'])]):
    y=180+150*j
    rect(48,y,1104,129,PALE if j%2==0 else ICE)
    text(66,y+34,header,18,TEAL,True)
    for l,line in enumerate(lines):text(67,y+69+l*29,line,14,DARK,width=1066)
title('실험 1    /    기존 분포 재현','기본 생성기의 분포와 예측 성능',
    'Ours는 Adaptive DAG다. 기존 비교의 합성표 1만 행 기준 결과를 재사용했다. C2ST는 0.5에 가까울수록 판별이 어렵다.',
    '기존 수치 범위 제외 분할과 카드별 할당, 분포 보정, 정답 포함 평가를 유지했다. Shoppers는 이 비교에서만 PageValues를 포함했다.')
rows=[[r.dataset,r.method,f'{r.eval_n:,}',*[f'{v:.4f}' for v in [r.pair,r.c2st,r.auc,r.f1]]] for r in bench.itertuples()]
table(170,['표','방법','평가 행 수','Pairwise TVD ↓','C2ST → 0.5','AUC ↑','F1 ↑'],rows,[160,170,133,180,145,140,125],37,2,(),14,4)
note(705,'비교 범위',['기본 생성기와 외부 방법의 기존 측정값을 유지했다. 최신 문헌의 모든 방법을 상대로 순위를 조사하지 않았다.',
                     '이후 실험은 실제 군집 전체를 제외한다. 여기의 수치를 가린 군집에서의 성능으로 읽을 수 없다.'])
figure('Type1_UMAP')
figure('Real_groups')
title('실험 2    /    UMAP 분리','지도가 갈라지는 이유를 대조군과 함께 확인했다',
      '혼합도는 각 행의 최근접 이웃 15개 중 다른 유형의 비율을 두 배 한 값이다. 0에 가까우면 분리되고, 1 부근이면 두 표가 고루 섞인다.',
      '시드 101의 동일한 3,000행과 고정한 실측 UMAP을 사용했다. 재추출은 같은 좌표를 반복하므로 혼합도가 낮게 나올 수 있다.')
rows=[]
for n in NAMES:
    for name in ['기본과 직전 방식','기본과 이번 방식','기본과 조건 일치 재추출','조건 일치 재추출과 이번 방식']:
        r=sep[(sep.dataset==n)&(sep.comparison==name)].mean(numeric_only=True)
        rows.append([n,name,tv(r.umap_mix),tv(r.feature_mix),tv(r.unforced_auc)])
table(167,['표','비교한 두 표','UMAP 혼합도','원특성 혼합도','미지정 변수 판별 AUC'],rows,[130,368,161,169,232],35,2,[2,3],14,4)
note(669,'분리와 신규성은 서로 다른 질문이다',[
    '지도에서 떨어진 것만으로 새로운 집단을 생성했다고 볼 수 없다. 드문 조건의 행만 반복해서 뽑아도 기본 합성표와 구분된다.',
    '판별 AUC는 세 조건을 지정한 열, 정답과 누출 위험 열을 제외하고 계산했다. 같은 특성 행을 같은 평가 분할에 놓았다.',
    '판별이 쉬운 이유가 실제 행동의 차이인지 생성 오류인지는 가린 실측과의 비교가 필요하다.'])
for n in NAMES:figure(n+'_overview')
title('실험 2    /    조건의 신규성','가설이 학습표와 기본 합성표에서 얼마나 드물었나?',
    '해당 조건을 만족하는 행 수다. 기본 9천 행은 세 번의 Type 1 결과를 합쳤고, 추가 9만 행은 다른 시드에서 독립적으로 뽑았다.',
    '가린 실측에서 제안한 세 조건이 나타나더라도 그 조건만으로 서로 다른 자연 집단이 존재한다고 결론 내릴 수 없다.')
rows=[]
for r in a.itertuples():
    rows.append([r.dataset,r.group,r.scenario,f'{r.train_hits:,}',f'{r.basic_hits:,}',f'{r.reference_hits:,}',f'{r.held_hits:,}'])
table(164,['표','가린 실측 집단','사전 1순위 조건','학습','기본 9천','추가 9만','가린 실측'],rows,[90,240,396,74,94,102,99],34,3,[3,6],12.6,5)
text(48,747,'학습 0건인 첫 제안들에서도 추가 9만 행에서 모두 같은 조건이 나왔다. 학습에서 이미 관측한 제안은 기존 집단에 대한 생성 실험으로 분류했다.',13,MUTE,width=1100)
text(48,771,'가린 실측에 해당자가 없었던 경우는 아래의 조건별 실측 비교에서 제외한다. 전체 커버리지와 예측 성능에는 그대로 포함한다.',13,MUTE,width=1100)

title('실험 2    /    복원과 정밀도','가린 실측 전체와 같은 조건의 실측을 구분했다',
    '왼쪽 세 비율은 전체 커버리지다. 오른쪽은 같은 조건을 만족하는 실측 중 가까운 합성 이웃이 있는 비율이다. 재추출은 조건이 일치하는 Type 1을 반복 추출했다.',
    '최근접 실측 15명 중 과반이 가린 집단 소속인 합성 행이 각 가린 실측의 다섯 번째 같은 집단 이웃 거리 안에 들어오면 복원으로 센다.')
rows=[]
for r in a.itertuples():
    rows.append([r.dataset,r.group,pc(r.basic_coverage),pc(r.resample_coverage),pc(r.coverage),f'{r.held_hits:,}',
                 percent(r.basic_target_coverage),percent(r.resample_target_coverage),percent(r.target_coverage),pc(r.precision)])
table(163,['표','가린 집단','기본','재추출','이번','해당 수','기본 일치','재추출 일치','이번 일치','이번 정밀도'],rows,[93,241,85,91,91,78,97,105,101,112],34,2,[4,8],12.4,5)
text(49,744,'정밀도는 위 소속 기준을 통과하고 가장 가까운 가린 실측의 반경 내에 있는 합성 행 비율이다. 모든 수치는 세 번의 평균이다.',13,MUTE,width=1100)
text(49,770,'조건에 맞는 고객이 한 명이면 한 명만 복원해도 100%가 된다. 해당 수와 전체 커버리지를 함께 해석해야 한다.',13,MUTE,width=1100)

title('실험 2    /    재추출 대조','실제로 뽑을 수 있는 표본 수를 같게 해도 나아졌나?',
    '각 조건에 맞는 기본 합성 행 수만큼 양쪽에서 비복원 추출했다. 같은 조건의 실측에서 평가했다. 미지정 변수의 쌍 TVD는 작을수록 유사하다.',
    '원본 행 번호를 반복하지 않고 시드별 10회 평균했다. 표의 마지막 열은 3천 행을 사용했을 때 기본 99,000행의 이웃 밖에서 더 복원한 실측 수다.')
rows=[]
for r in a.itertuples():
    rows.append([r.dataset,r.group,f'{r.equal_n:,.0f}',f'{r.held_hits:,}',percent(r.equal_basic_target_coverage),percent(r.equal_target_coverage),
                 tv(r.equal_basic_target_pair),tv(r.equal_target_pair),num(r.additional_99000) if r.held_hits else '—'])
table(163,['표','가린 집단','비교 수','실측 수','기본 복원율','이번 복원율','기본 TVD','이번 TVD','추가 도달 수'],rows,[93,255,90,81,120,115,105,105,126],34,2,[5,7],12.6,5)
text(48,744,'기본 합성표의 이웃은 조건 일치와 과반 소속 여부를 묻지 않고 거리만 확인했다. 이런 이웃이 하나도 없는 실측을 이번에 복원한 경우만 추가 도달로 셌다.',13,MUTE,width=1100)
text(48,770,'기본 합성 표본 수가 작은 경우 비교의 변동성이 크다. 행 수를 늘려 생긴 효과와 동일한 표본 수에서 더 나은 생성의 증거를 구분해야 한다.',13,MUTE,width=1100)

title('실험 2    /    비중과 행동','조건을 강제하지 않은 열에서도 실측과 닮았나?',
    '첫 제안의 조건에 해당하는 실측이 있는 분할만 추가 행동을 검증했다. 방향은 학습 전체 대비 높거나 낮을지 GPT가 예측한 결과다.',
    '조건에 해당하는 실측 수가 매우 작은 경우도 있다. 각각의 실측 수와 예측 방향, 생성 빈도와 오차는 결과표의 9번 시트에서 확인할 수 있다.')
rows=[]
for n,r in g.iterrows():
    d=a[a.dataset==n]
    c=read('forecast').query('dataset==@n and rank==1 and arm=="Type 2" and held_hits>0')
    rows.append([n,f'{int(c.forecast_correct.sum())} / {len(c)}',pc(r.resample_absolute_error),pc(r.absolute_error),
                 tv(r.basic_pair),tv(r.pair),pc(r.basic_unique),pc(r['unique'])])
table(175,['표','방향 일치','재추출 오차','이번 오차','기본 쌍 TVD','이번 쌍 TVD','기본 고유 비율','이번 고유 비율'],rows,
    [126,122,134,122,143,143,152,157],41,1,[3,5],13)
note(394,'어떤 수치를 비교했나',[
    '오차는 같은 조건의 가린 실측과 각 방법의 추가 행동 비율 간 절대 차이다. 오른쪽 쌍 TVD는 가린 실측 전체를 기준으로 했다.',
    '조건을 지정한 세 열과 정답 등을 제외했다. 고유 비율은 평가용 특성에서 중복을 제거한 수를 전체 합성 행 수로 나눴다.',
    '비슷한 행동을 공유하는 집단을 생성하므로 고유 비율이 낮아질 수 있다. 새로운 행을 만들었다는 사실이 새로운 집단을 뜻하지는 않는다.'])
note(560,'Shoppers에서 계정 페이지를 이용하는 재방문 집단을 가린 경우',[
    '재방문하면서 정보 페이지를 보지 않고 계정 페이지를 연 세션은 학습 8,924건 중 0건이었다. 추가로 생성한 Type 1에서는 9만 건 중 19건이었다.',
    '가린 실측은 3,406건 모두 해당했다. 3천 행으로 복원하면 조건 일치 재추출은 약 1.5%, 이번 집단 생성은 약 87.6%를 덮었다.',
    '양쪽에서 19건씩 추출하면 각각 약 1.5%, 2.0%였다. 같은 행동을 따르는 많은 사례를 생성할 수 있다는 점이 큰 차이를 만들었다.',
    '기본 99,000행의 이웃에 없던 실측도 평균 2,930건을 더 덮었다. 기존 방식의 생성 가능 범위를 이론적으로 벗어났다고 단정할 수는 없다.'])

title('실험 2    /    원본 행 일치 검사','원본 행과 전 열이 같은 합성 행을 따로 확인했다',
    '세 제안과 세 반복을 모두 포함한 Type 2 결과다. 일치 수는 원본에 같은 행이 한 건 이상 있는 합성 행의 수다. 같은 원본에 여러 번 일치할 수 있다.',
    '정답 외 특성이 같은 실측과의 일치도 제거했다. 서로 다른 실험 파일 간 중복이나 유사 행은 제한하지 않았다. 이는 형식적 개인정보 보호 보장이 아니다.')
audit=read('collisions').query('rank>0').groupby('dataset').sum(numeric_only=True)
delivery=read('delivery').groupby('dataset').sum(numeric_only=True)
sensitivity=read('sensitivity')
rows=[]
for n,r in audit.iterrows():
    f=delivery.loc[n]
    rows.append([n,*[f'{v:,.0f}' for v in [r.rows,r.train,r.hidden,r.any_real,r.any_no_label,f.refilled,f.real_matches]]])
table(168,['표','평가한 행','학습 일치','가린 실측 일치','전 열 일치','정답 제외 일치','재생성 수','전달본 일치'],rows,[134,128,114,155,126,154,120,134],38,1,[4,7],13.5)
note(365,'평가에 쓰인 합성표와 전달용 합성표를 구분했다',[
    '실험을 마친 뒤 원본과 정답 외 모든 열이 같은 행과 파일 내 중복 행을 뺐다. 같은 가설로 다시 생성하고 각 파일을 3천 행으로 채웠다.',
    'Adult 13열, Credit 24열, Shoppers 17열을 대조했다. 표본 가중치, 중복 학력 코드, 고객 ID, PageValues 등 생성하지 않은 열은 제외했다.',
    '가린 실측에 우연히 일치한 행도 있다. 전 열의 일치가 곧 원본을 직접 복사했다는 뜻은 아니다.'])
rows=[]
for n in NAMES:
    part=sensitivity[sensitivity.dataset==n].groupby('arm').mean(numeric_only=True)
    rows.append([n,pc(part.loc['평가용','coverage']),pc(part.loc['평가용','excluded_coverage']),pc(part.loc['전달용','coverage'])])
table(495,['첫 제안의 전체 커버리지','평가용 3천 행','실측 일치 행 제외 후','전달용 재생성 후'],rows,[350,200,265,265],36,1,[2],13.5)
note(688,'표를 사용할 때',[
    '전달용은 가린 실측의 특성까지 참고한 사후 처리본이다. 위 결과는 민감도 확인용이다. 주결과와 예측은 처리 전에 생성한 표를 사용했다.',
    '전달용은 각 파일에서 입력 특성이 중복되지 않는다. 다른 실험 파일을 한 표처럼 합쳐 쓰지 않는다.'])
title('실험 3    /    집단별 예측','가린 집단에서 필요한 예측이 개선됐나?',
    '예측 상위 100명 중 실제 양성 수다. 실측만 학습한 경우와 네 가지 추가 방법을 비교했다. 마지막 열은 Type 2에서 Type 1을 뺀 차이의 95% 구간이다.',
    '평가 행만 2천 회 짝지어 재표집했다. 구간에 재학습·군집 불확실성과 여러 과제를 비교한 영향은 반영하지 않았다.')
rows=[]
for r in q.itertuples():
    rows.append([r.dataset,r.group,r.task,r.real_hits,r.repeat_hits,r.basic_hits,r.matched_hits,r.hits,f'[{r.type1_lo:.0f}, {r.type1_hi:.0f}]'])
table(165,['표','가린 실측 집단','예측 과제','실측','재추출','기본','조건 일치','이번','기본 대비'],rows,[96,217,298,64,74,64,97,61,90],34,3,[7],12.7,5)
text(48,745,'재추출은 실제 학습표에서 뽑은 행을 추가한 경우다. 조건 일치는 시나리오의 세 조건을 충족하는 Type 1 행을 반복해 추가한 경우다.',13,MUTE,width=1100)
text(48,771,f'같은 과제와 시드의 추가 행 수를 맞췄다. 적격 행을 한 건도 추가할 수 없었던 과제는 {int((q.add_max==0).sum())}개다. 자세한 수는 10번 시트에 있다.',13,MUTE,width=1100)

title('실험 3    /    전체 및 집단별 비교','과제별 평균 예측 성능과 해석 범위',
    '각 칸은 AUC와 상위 100명의 평균 적중 수다. 전체 과제에서 Adult는 연소득 5만 달러 초과, Credit은 다음 달 채무불이행, Shoppers는 구매를 예측한다.',
    '이후 부록은 15개 분할을 각각 확대해 보여준다. 직전 실험을 보고 개선한 결과로, 새로운 외부 데이터에서 평가할 필요가 있다.')
rows=[]
for scope in ['전체','집단별']:
    for n in NAMES:
        s=tasks[(tasks.dataset==n)&(tasks.scope==scope)].mean(numeric_only=True)
        rows.append([scope,n,*[f'{s[k+"auc"]:.4f}  /  {s[k+"hits"]:.1f}명' for k in ['real_','repeat_','basic_','matched_','']]])
table(169,['범위','표','실측만','실측 재추출','Type 1','조건 일치 재추출','Type 2'],rows,[90,116,175,175,175,180,174],38,2,[6],13.5,3)
note(484,'주장할 수 있는 범위',[
    '세 사건을 만족하는 행을 독립적으로 생성할 수 있었다. 특정 집단에 집중한 결과가 가린 실측과 잘 맞는 경우도 있었고, 실제로 해당자가 없는 경우도 있었다.',
    '학습에서 관측되지 않은 집단의 조건도 기본 생성기가 만든 사례가 있다. 더 넓게 도달했다는 사실과 다른 종류의 집단을 발견했다는 주장은 구분한다.',
    '일부 집단에 편중된 추가 표로 전체를 학습하면 예측이 나빠질 수 있다. 상위 100명에서 이미 100명을 맞히는 과제도 있다.'])
note(650,'다음 검증에서 필요한 것',[
    '여러 실측 표에 걸쳐 반복되는 제약을 먼저 확인한다. 추가 행동이 왜 달라질지 사전에 예측하고 세 조건을 맞춘 이후의 결과로 검증한다.',
    '가설마다 얼마나 많이 생성해야 하는지도 정해야 한다. 이번에 사용한 집단 100% 구성은 집단 자체의 평가를 위한 설정이다.',
    '추가 표의 혼합 비율이나 가설을 가린 집단의 성능을 보고 선택하면 이번 평가를 독립적 검증으로 쓸 수 없다.'])
for n in NAMES:figure(n+'_all')
for n in NAMES:
    for j in range(1,6):figure(n+'_shared_'+str(j))
pdf.set_metadata({'title':'SJDS | 기본 생성과 시나리오 집단의 구분','author':'SJDS'})
pdf.save(STUDY/'SJDS_results.pdf',deflate=True,garbage=4)
print('pages',len(pdf))
