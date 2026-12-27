"""Render the Korean review report using the inspected aggregate files."""
from charts import *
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
results=read('primary')
rel=read('relationships')
miss=rel.query('train_hits==0')
q=read('utility_primary').query('scope=="집단별"')
avg=results.groupby('dataset').mean(numeric_only=True)
def cards(entries):
    for i,(num,caption,detail) in enumerate(entries):
        x=48+374*i
        rect(x,171,355,137,ICE if i==0 else PALE)
        text(x+18,218,num,30,TEAL,True)
        text(x+18,253,caption,15,DARK,True,width=319)
        text(x+18,282,detail,12,MUTE,width=319)

title('연구 미팅    /    결론','학습표에 없던 집단을 가린 실측에서 확인했다',
 '남은 표에 있는 변수 간 관계로 빠진 집단을 제안했다. 그 집단의 존재, 행동의 변화, 예측 효용을 따로 검증했다.',
 '동일한 군집 분할을 여러 연구 단계에서 사용했다. 이 자료는 탐색 결과이며 독립 외부 검증은 수행하지 않았다.')
cards([('14 / 14','학습표에서 0건이던 제안을 실측에서 확인','45개 제안 중 31개는 학습표에도 존재'),
 ('2건','직전 세 제안에 없던 미관측 조건','Credit 1,434명과 Adult 162명'),
 ('2 / 9','추가 관계의 변화 방향을 맞힌 경우','실측 두 하위집단이 각각 10명 이상일 때')])
table(343,['표','학습에서 관측되지 않은 시나리오','학습 실측','가린 실측','기본 합성 9만 행'],[
 ['Credit','5월과 8월 미사용 표시, 6월 청구액 0','0 / 23,321','1,434 / 6,679','41행'],
 ['Adult','대학 일부 이수, 이혼, 판매직','0 / 37,692','162 / 11,150','103행']],[95,395,145,155,155],43,2,[3],15)
note(530,'미팅에서 강조할 근거',['두 사례는 직전 실험에서 후보로 제시됐지만 선택되지 않았다. 이번에는 가린 실측을 평가하기 전에 각각 두 번째 제안으로 채택했다.',
 '두 표에서 관측되지 않은 상황을 학습표의 부분적인 관계에서 추론했고, 실제 기록에서 그 조건을 만족하는 사람이 다수 확인됐다.'])
note(662,'주장의 한계',['기본 생성기에서도 같은 조건이 드물게 나왔다. 두 사례 모두 GPT가 예측한 추가 관계의 변화 방향은 실측과 반대였다.',
 '후보 선별에 기여한 통계적 근거와 GPT의 선별 능력은 구분해야 한다. 학습표에 0건이던 미선택 후보 5개도 모두 가린 표에 있었다.'])

title('연구 방법','세 가지 상황을 제안하고 행동 관계를 검증한다',
 '생성에 사용하는 정보와 평가에만 사용하는 정보를 분리했다. 각 학습표에서 세 가지 가설을 새로 제안받았다.',
 'GPT-4.1-mini 독립 호출 15회, 총 $0.0182476. 가설 후보와 검증용 변수 목록은 연구자가 설계한 통계 절차로 구성했다.')
for i,(h,notes) in enumerate([
 ('01   학습표에서 근거 찾기',['두 조건씩 성립하는 사람이 충분하지만 세 조건 모두를 만족하는 사람이 쌍별 빈도에서 예상한 수보다 적은 경우를 찾는다.',
  '학습표를 나눈 두 부분에서 모두 확인한다. Credit은 관측되지 않은 패턴이 다른 기간에도 나타나는지 살핀다.']),
 ('02   시나리오 제안',['LLM이 집계로만 10개 후보 중 세 가지를 선택한다. 서로 다른 변수 쌍 두 개의 관계가 학습표 전체보다 커질지 작아질지 예측한다.',
  '가설별로 두 집단에서 특정 행동을 보인 비율의 차이를 비교한다. 가린 집단이나 미래 정보, 정답, 원본 행은 전달하지 않았다.']),
 ('03   생성 명세와 Adaptive DAG',['정확히 두 조건을 만족한 부분집단에서 조건부 분포를 학습한다. 관계 하나의 생성 목표를 정하고 후보 행을 그 목표에 가깝게 뽑는다.',
  '관측 부족량과 부분집단 인원에 따라 세 가설에 총 3,000행을 배분한다. 두 번째 관계의 목표값은 생성에 사용하지 않는다.']),
 ('04   가린 실측에서 검증',['각 표의 UMAP에서 가까운 행을 다섯 군집으로 나눠 한 군집씩 통째로 가린다. 나머지 네 군집만 가설과 생성에 사용한다.',
  '세 시드의 결과를 평균한다. 동일한 조건의 Type 1 재추출과 비교하고, 원래 특성 공간에서 복원율을 계산한다.'])]):
    note(194+144*i,h,notes)
title('Experiment 1    /    기존 분포 재현','기본 생성기 성능은 이전과 같은 조건으로 비교했다',
 'Ours는 Adaptive DAG다. 기본 생성기가 동일해 이전 10,000행 벤치마크를 재사용했다. C2ST는 0.5에 가까울수록 좋다.',
 '이 실험의 분할·열 구성은 군집을 가리는 실험과 다르다. 특히 Shoppers의 PageValues는 기존 벤치마크에만 포함된다.')
table(174,['표','방법','Pairwise TVD ↓','C2ST','AUC ↑','F1 ↑'],[[r.dataset,r.method,f'{r.pair:.4f}',f'{r.c2st:.4f}',f'{r.auc:.4f}',f'{r.f1:.4f}'] for r in bench.itertuples()],[140,155,180,140,140,140],39,2,[],15,4)
note(727,'세 데이터셋에서 Ours의 변수 쌍 분포 차이가 가장 작았다.',['기본 합성 품질과 새로운 시나리오의 실재 여부는 별도 문제다. 비교 대상은 표에 수록한 세 가지 방법이다.'])
title('Experiment 2    /    학습에서 0건이던 가설','어떤 조건의 사람들이 실제로 가려져 있었나?',
 '대조군은 같은 조건에 맞는 Type 1을 가설별 배정량까지 반복했다. 마지막 두 열의 분모는 해당 조건을 만족하는 가린 실측이다.',
 '모든 행에서 학습 관측은 0건이다. 실측에 3명만 해당하는 경우도 있다. 여러 조건이 동일 고객을 포함할 수 있다.')
table(161,['표','세 조건을 모두 충족한 집단','가린 실측','9만 행 중','배정량','재추출 복원율','이번 복원율'],
 [[v.dataset,v.scenario,f'{v.held_hits:,}',str(v.reference_hits),str(v.n),pc(v.matched_coverage),pc(v.ours_coverage)] for v in miss.itertuples()],
 [92,395,92,95,84,130,116],36,2,[2,6],13)
note(744,'학습표에서 관측되지 않은 조건 14개 모두에 대해 Type 1 표본에도 해당자가 있었다.',['이번 방법으로 조건에 맞는 실측을 더 넓게 복원한 경우는 12개다. 실제 행 수를 맞춘 결과도 뒤에서 비교한다.'])
figure('Credit_case')
figure('Adult_case')
title('Experiment 2    /    집단 전체','여러 가설을 합치자 더 넓은 범위를 복원했다',
 '전체 커버리지는 가린 실측 중 가까운 합성 이웃이 생긴 비율이고, 정밀도는 합성 행 중 가린 집단 가까이에 있는 비율이다.',
 '판정에는 최근접 실측 15명 중 가린 집단 8명 이상과 가린 실측의 다섯 번째 같은 집단 이웃까지의 반경을 사용했다.')
rows=[]
for n,s in list(avg.iterrows())+[('평균',results.mean(numeric_only=True))]:
    rows.append([n,*[pc(s[k]) for k in ['basic_coverage','previous_coverage','matched_coverage','ours_coverage','previous_precision','ours_precision']]])
table(173,['표','Type 1','직전 단일 가설','조건 일치 재추출','이번 세 가설','직전 정밀도','이번 정밀도'],rows,[114,108,155,168,144,135,135],43,1,[4,6],14)
note(447,'평균 커버리지 16.45% → 22.87%    /    정밀도 56.72% → 31.26%',[
 '15개 분할 중 10개에서 Type 1보다, 9개에서 직전 방식보다 커버리지가 높았다. 중앙값은 직전 3.76%에서 10.77%로 올랐다.',
 '세 가설을 섞으면서 가린 집단에서 먼 행도 늘었다. Credit은 개선 뒤에도 전체 커버리지가 기본 합성보다 낮았다.'])
note(589,'혼합표 전체의 개선이 미관측 집단만의 효과를 나타내지는 않는다.',[
 '미관측 가설에 배정한 행은 21.06%다. 이 행들만 남긴 가린 집단 전체 커버리지는 12.35%였고 해당 가설이 없는 5개 분할은 0으로 포함했다.',
 '나머지 행은 학습에서도 보였던 조건에 배정됐다. 커버리지는 서로 겹칠 수 있어 단순 차감으로 각 가설의 기여도를 분리할 수 없다.',
 'UMAP에서 Type 1과의 혼합도는 직전 0.105, 이번 0.281, 조건 일치 재추출 0.248이었다. 시각적 분리만으로 신규성을 판정할 수 없다.'])
title('Experiment 2    /    같은 조건과 관계','가설에서 지정하지 않은 변수까지 복원했나?',
 '미관측 가설 14개 중 검증용 두 하위집단에 각각 10명 이상 있던 실측은 9개, Type 1과 Type 2에도 충분한 표본이 있던 경우는 7개다.',
 '표본 수를 맞춘 관계 오차는 사후 점검이다. 반복 재추출의 표본 오차, 동일 분할 재사용과 조건 간 중복을 감안해야 한다.')
table(173,['비교 지표','비교 단위','같은 조건의 Type 1','이번 Type 2'],[
 ['해당 실측 커버리지 ↑','배정량 동일, 14개','49.28%','79.34%'],
 ['해당 실측 커버리지 ↑','반복 전 행 수 동일, 14개','49.45%','45.91%'],
 ['미지정 변수의 쌍 TVD ↓','반복 전 행 수 동일, 14개','0.3341','0.3483'],
 ['검증 관계의 평균 절대오차 ↓','확보한 표본 전체, 7개','10.74%p','3.94%p'],
 ['검증 관계의 평균 절대오차 ↓','하위집단별 표본 수 동일, 7개','10.74%p','7.41%p'],
 ['검증 관계의 평균 절대오차 ↓','생성용 관계 구성비도 일치, 5개','5.72%p','2.89%p']],
 [350,315,245,190],42,2,[3],14)
note(523,'GPT의 방향 예측과 생성한 행의 실제 관계는 따로 평가했다.',[
 'GPT가 학습표 대비 변화 방향을 맞힌 경우는 생성용 관계 1/10, 검증용 관계 2/9였다. 후자 중 하나는 결과 변수가 모두 같았다.',
 '생성기에 직접 지정하지 않은 관계는 7개 중 6개에서 같은 조건의 기본 합성보다 실측에 가까웠다. 하위집단별 수를 맞추면 5개였다.'])
note(676,'표본 수를 맞추면 집단 전체를 더 잘 복원한다는 증거가 약해졌다.',[
 '배정량만 같을 때는 대조군이 같은 행을 반복한다. 원래 표본 수까지 맞추면 커버리지와 쌍 TVD의 평균에서 Type 1이 앞섰다.'])
title('Experiment 3    /    집단별 예측','가린 집단의 예측 상위 100명 중 실제 양성은 몇 명인가?',
 '각 과제 안에서 적격한 추가 행 수를 맞췄다. 마지막 열은 Type 2와 Type 1의 차이에 대한 평가 행 재표집 95% 구간이다.',
 '세 시드 예측 평균, XGBoost, 동일 실측 고객을 2천 회 재표집했다. 분할과 모델은 고정했다. 한 과제는 적격 행이 없어 추가 학습을 하지 못했다.')
rows=[[v.dataset,v.group,v.task,*[str(vv) for vv in (v.real_hits,v.repeat_hits,v.basic_hits,v.matched_hits,v.hits)],f'[{v.type1_lo:g}, {v.type1_hi:g}]'] for v in q.itertuples()]
table(167,['표','가린 집단','예측 과제','실측','재추출','Type 1','조건 일치','Type 2','차이 구간'],rows,[85,215,261,58,69,69,88,72,93],34,3,[7],12.8,5)
note(749,'네 비교군을 모두 앞선 3개 과제에서 차이의 95% 구간은 모두 0을 포함했다.',['높은 사용률과 반복 이월, 반복 연체에서의 두 개선은 학습에서도 관측된 가설을 조합한 결과다.'])
title('해석    /    미팅에서 결정할 사항','실제 집단의 존재와 내부 행동 예측을 분리해 보고한다',
 '이번 실험으로 확인한 범위와 아직 판단할 수 없는 범위를 구분했다.',
 '실험 후 전달본은 전체 실측 대조를 거쳤다. 아래 모든 성능 수치는 그 이전의 고정 평가 표에서 측정했다.')
note(188,'연구 질문에 대해 확인한 것',['학습표에 없던 집단의 조건을 제안했고, 가린 실제 집단 안에서 해당자를 확인했다. 특정 조건에 맞는 행을 많이 확보할 수 있었다.',
 '45개 가설 중 17개는 직전 세 제안에 포함되지 않은 조건이었다. 그중 학습에서도 관측되지 않은 두 사례가 이번 발표의 중심이다.'])
note(326,'근거가 제한적인 것',['기본 합성도 학습에 없던 조건 14개를 만들었다. 두 새 사례 모두 생성용 관계까지 맞춘 더 엄격한 Type 1 대조군은 빈 칸 때문에 구성할 수 없었다.',
 '통계적으로 선별한 조건과 LLM이 예상한 행동을 따로 공개했다. 자연어 응답에 포함된 근거 없는 지역 추정은 분석에 사용하지 않았다.'])
table(440,['표','평가한 행','원본 모든 생성 열 일치','정답 제외 입력 일치','전달본 원본 일치'],
 [[n,'45,000',f'{v.full_match:,}',f'{v.input_match:,}','0'] for n,v in read('duplicates').groupby('dataset').sum(numeric_only=True).iterrows()],
 [150,155,255,205,195],39,1,[4],14)
note(651,'연구 범위 제안',['미관측 집단의 제안과 실측 확인을 주요 결과로 두고, 유용성과 행동의 방향은 제한적인 탐색 결과로 제시한다.',
 '다음 검증에서는 처음 보는 자료를 남겨두고 통계적 후보만 사용한 경우와 LLM의 추가 기여를 분리하는 것이 우선이다.'])
for n in NAMES:figure(n+'_overview')
figure('Real_groups')
figure('Type1_UMAP')
pdf.set_metadata({'title':'SJDS | 관측되지 않았던 집단을 가린 실측에서 확인하기','author':'SJDS'})
pdf.save(STUDY/'SJDS_meeting.pdf',deflate=True,garbage=4)
print('pages',len(pdf))
