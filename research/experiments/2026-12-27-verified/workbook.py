"""Korean tables for the meeting, with descriptive group and task names."""
import pandas as pd
import numpy as np
import xlsxwriter, math, unicodedata
from pathlib import Path
root=Path(__file__).resolve().parent
def read(k):return pd.read_csv(root/'results'/f'{k}.csv')
book=xlsxwriter.Workbook(str(root/'SJDS_verified_results.xlsx'),{'strings_to_formulas':False,'strings_to_urls':False})
title=book.add_format(dict(bold=True,font_size=16,font_color='white',bg_color='#142C45',valign='vcenter',indent=1))
caption=book.add_format(dict(font_size=10,font_color='#255273',bg_color='#E8F1F7',valign='vcenter',text_wrap=True,indent=1))
hdr=book.add_format(dict(bold=True,font_color='white',bg_color='#007A73',valign='vcenter',text_wrap=True,align='center'))
def width(x):return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in x)
fmt={}
for t,code in [('t',None),('n','#,##0'),('p','0.00%'),('d','0.0000'),('a','0.0')]:
    for stripe in (0,1):
        spec=dict(font_size=10,bg_color=['#FFFFFF','#F1F6FA'][stripe],font_color='#142D46',valign='vcenter',text_wrap=True,indent=1)
        if code:spec.update(num_format=code,align='right')
        fmt[t,stripe]=book.add_format(spec)
def sheet(label,headline,note,df,cols):
    ws=book.add_worksheet(label)
    ws.hide_gridlines(2)
    ws.freeze_panes(4,2)
    ws.set_zoom(85)
    ws.set_tab_color('#008878')
    ws.set_row(0,38);ws.set_row(1,40);ws.set_row(2,6);ws.set_row(3,43)
    ws.merge_range(0,0,0,len(cols)-1,headline,title)
    ws.merge_range(1,0,1,len(cols)-1,note,caption)
    for i,(k,name,w,typ) in enumerate(cols):
        ws.set_column(i,i,w)
        ws.write(3,i,name,hdr)
    for i,row in enumerate(df.to_dict('records'),4):
        lines=1
        for j,(k,name,w,typ) in enumerate(cols):
            x=row[k]
            if pd.isna(x):x='—'
            if isinstance(x,bool):x='예' if x else '아니오'
            if isinstance(x,str):lines=max(lines,math.ceil(width(x)/max(4,(w-3)*.87)))
            ws.write(i,j,x,fmt[typ,i%2])
        ws.set_row(i,max(28,lines*18+10))
    ws.autofilter(3,0,len(df)+3,len(cols)-1)
    ws.set_landscape();ws.fit_to_pages(1,0);ws.repeat_rows(0,3)
def txt(k,s,w=20):return (k,s,w,'t')
def pct(k,s,w=15):return (k,s,w,'p')
def num(k,s,w=14):return (k,s,w,'n')
def avg(k,s,w=14):return (k,s,w,'a')
def dec(k,s,w=14):return (k,s,w,'d')
D=txt('dataset','데이터셋',15)
G=txt('group','가린 실측 집단',32)
S=txt('scenario','실행 조건',47)
u=read('summary')
c=read('cases').merge(read('wording')[['dataset','fold','rank','discrepancy','direction_hit']],on=['dataset','fold','rank'])
for k in ['direction','check']:c[k]=c[k].map({'higher':'증가','lower':'감소'})
c['decision']=c['omit'].fillna('생성')
c['change_note']=c.skip_change.fillna('조정 시도')
c.loc[c.allocation==0,'change_note']='보류'
c.loc[(c.allocation>0)&c.generated_D.isna(),'change_note']='한쪽 행동이 없어 관계 계산 불가'
c['text_status']=c.discrepancy.fillna('뚜렷한 차이 미확인')
c['check_note']=np.where(~c.valid_check,'통계 검증 보류',np.where(c.held_hits<20,'가린 실측 20명 미만',np.where(c.correct==True,'일치','불일치')))
cov=[pct('basic_coverage','Type 1 복원율'),pct('matched_coverage','같은 조건 재추출 복원율'),pct('ours_coverage','Type 2 복원율'),pct('ours_precision','Type 2 정밀도'),pct('ours_unique','고유 특성 비율')]
hits=[avg('real_hits','실측만'),avg('repeat_hits','실측 재추출'),avg('basic_hits','Type 1 추가'),avg('matched_hits','조건 일치 재추출 추가',17),avg('hits','Type 2 추가')]
sheet('요약','전체 실험 요약   /   각 집단을 한 번씩 가린 15개 분할','Type 2는 생성 시도를 뜻한다. 전체 복원율은 가린 실측 전체가 분모다. 적중 수는 집단별 과제에서 우선순위 상위 100명 중 실제 해당자 수다.',u,[D,num('accepted','생성한 제안 수'),num('accepted_absent','학습 0건 중 생성한 제안 수',17),num('accepted_confirmed','그중 실측에 있는 제안 수',17),*cov,*hits])
sheet('기존 분포','실험 1   /   기존 분포 재현','Ours는 Adaptive DAG다. Ours를 같은 설정에서 다시 실행했다. 나머지 세 방법은 기존 벤치마크 결과다. C2ST는 0.5에 가까울수록 좋다.',read('benchmark'),[D,txt('method','방법'),num('n','생성 행'),num('eval_n','평가 행'),dec('pair','Pairwise TVD ↓'),dec('c2st','C2ST'),dec('auc','AUC ↑'),dec('f1','F1 ↑'),pct('copy','학습표와 일치')])
sheet('집단별 복원','실험 2   /   실제 집단 전체 복원','각 방법에 3,000행을 배정하고 시드 세 개를 평균했다. 복원율과 정밀도는 UMAP과 별도로 원래 특성 공간에서 계산했다.',read('primary'),[D,G,num('training','학습 행'),num('held','가린 행'),*cov,pct('basic_precision','Type 1 정밀도'),pct('matched_precision','재추출 정밀도'),dec('basic_pair','Type 1 쌍 TVD'),dec('ours_pair','Type 2 쌍 TVD')])
sheet('제안과 근거','실험 2   /   제안 45개의 관측 여부와 배정','한 행은 한 번의 제안이다. 분할별로 겹치는 고객이 있을 수 있다. 오른쪽에 표에서 확인할 수 없는 내용과 추가 점검 사항을 표시했다.',c,[D,G,S,txt('decision','생성 여부 및 사유',30),num('train_hits','학습 충족 수'),num('reference_hits','Type 1 9만 행 중 충족 수'),num('held_hits','가린 실측 충족 수'),num('allocation','시드별 배정 행'),txt('situation_ko','GPT가 제안한 상황',46),txt('text_status','검증 범위와 한계',42),txt('why_it_matters_ko','놓칠 수 있는 판단 · GPT 원문',56),txt('caution','추가 검토 · GPT 원문',50)])
sheet('변수 관계','실험 2   /   생성에 반영하도록 제안한 관계','앞 행동 여부에 따른 뒤 행동의 비율 차이를 구했다. GPT의 예측은 전체 학습표와 비교한다. 조정하지 못한 사례도 표시했다.',c,[D,G,S,txt('x_label','앞 행동',24),txt('y_label','뒤 행동',24),txt('direction','예측 방향',12),txt('change_note','조정 여부 및 사유',28),pct('base','전체 학습'),pct('target','조정 목표'),pct('generated_D','생성 결과'),pct('held_D','조건 일치 실측'),pct('matched_D','같은 조건 Type 1'),txt('direction_hit','방향 적중',14)])
sheet('별도 예측','실험 2   /   직접 조정하지 않은 행동','가린 실측 중 세 조건을 만족하는 사례가 20명 이상이며 앞에서 사용한 열과 겹치지 않아야 방향을 비교한다. 요약에서는 생성한 제안만 센다.',c,[D,G,S,txt('decision','생성 여부',30),txt('z_label','추가 행동',26),txt('check','예측 방향',12),pct('base_rate','전체 학습'),pct('held_rate','조건 일치 실측'),pct('generated_rate','생성 결과'),pct('matched_rate','같은 조건 Type 1'),txt('check_note','방향 적중',23)])
ids=['dataset','fold','rank']
e=read('equal').groupby(ids+['arm'])[['equal_coverage','equal_pair','equal_n']].mean().unstack('arm')
e.columns=['_'.join(col) for col in e.columns]
eq=c.merge(e.reset_index(),on=ids)
sheet('같은 수 비교','실험 2   /   같은 조건과 같은 행 수에서 복원','가린 실측에 해당자가 있는 생성 제안별로 양쪽에서 같은 수를 비복원 추출했다. 지정 열을 제외하고 쌍별 TVD를 계산했다. 전체 집단 복원율과 분모가 다르다.',eq,[D,G,S,num('held_hits','조건 일치 실측'),num('equal_n_ours','비교 행 수'),pct('equal_coverage_matched','조건 일치 Type 1 복원율'),pct('equal_coverage_ours','Type 2 복원율'),dec('equal_pair_matched','조건 일치 Type 1 쌍 TVD'),dec('equal_pair_ours','Type 2 쌍 TVD')])
for scope in ['집단별','전체']:
    sheet(scope+' 예측','실험 3   /   '+scope+' 과제에서 상위 100명 중 실제 해당자 수','추가 표본 수는 각 시드 안에서 동일하게 맞췄다. 차이의 95% 구간은 가린 실측 기준이다. 추가량이 0이면 해당 실험에서 증강 효과를 확인할 수 없다.',read('utility_primary').query('scope==@scope'),[D,G,txt('task','예측 과제',40),num('eligible','평가 대상'),num('positive','실제 해당자'),num('add_min','최소 추가'),num('add_max','최대 추가'),*hits,num('type1_lo','Type 1 대비 하한'),num('type1_hi','Type 1 대비 상한'),txt('won','모든 대조군 앞섬',16)])
sheet('원본 일치','실험 2   /   평가용 합성표와 실제 표의 일치','생성에 사용한 모든 열과 정답을 뺀 입력을 각각 비교했다. 후처리한 별도 전달용 파일은 평가에 사용하지 않았다.',read('duplicates'),[D,G,num('seed','시드'),num('n','행 수'),num('full_match','전 열 일치'),num('input_match','입력 일치'),num('train_match','학습표 전 열 일치'),num('hidden_match','가린 표 전 열 일치'),num('repeat','내부 입력 중복')])
sheet('통계 검토','제안별 통계 근거와 검토 기록','두 조건만 성립한 세 집단은 각각 학습표 양쪽에서 5건 이상이어야 한다. 기대수는 세 쌍의 공동 빈도를 유지한 최대 엔트로피 표의 값이다. 검토 모델은 제안 모델과 동일하다.',c,[D,G,txt('situation','상황 가설',50),txt('anchor_label','LLM이 정한 단서',26),S,num('tested','단서 포함 조합'),num('count','선별 조건 통과'),num('ab','첫째·둘째만'),num('ac','첫째·셋째만'),num('bc','둘째·셋째만'),num('train_hits','세 조건 동시 관측'),dec('expected','기대수'),num('lower_support','양쪽 최소 근거'),txt('status','통계 검토',25),txt('compatible','모델의 양립 판정'),txt('caution','검토 의견',50)])
sheet('학습 미관측 8건','실험 2   /   세 조건과 설명 속 세부 행동을 따로 점검','추가 기준은 제안을 본 후 채점 전에 정한 근사값이다. 확인 불가 항목에는 숫자가 없다. 생성 수는 세 시드 합계이며 같은 사람이 중복될 수 있다.',read('observable'),[D,G,txt('situation','상황 가설',46),txt('anchor_label','제안 단서',24),S,num('held_hits','가린 실측'),num('reference_hits','기본 합성 9만 행 중'),num('generated','시나리오 생성'),txt('additional','추가로 확인한 조건',39),num('strict_held','추가 조건 충족 실측'),num('strict_ref','추가 조건 충족 기본 합성'),num('strict_generated','추가 조건 충족 이번 생성'),txt('discrepancy','해석 한계',48)])
sheet('학습 미관측 복원','실험 2   /   각 조건을 만족한 실측에서 같은 조건의 합성 이웃이 있는 비율','탐색 분석이다. 기본 합성은 3천 행 전체에서, 재추출과 이번 생성은 해당 제안에 배정한 행에서 조건을 충족한 것만 사용했다. 복원 수와 비율은 세 시드 평균이다.',read('detail_mean'),[D,G,S,txt('condition','추가 점검 유무',38),txt('prior','과거 후보 선택 실험과 동일 조건',18),txt('arm','방법',25),num('budget','사용한 행'),avg('matched','조건 일치 합성 수'),num('held_matches','조건 일치 실측 수'),avg('covered','그중 복원 수'),pct('coverage','해당 실측 복원율'),pct('whole','가린 전체 복원율')])
w=c.merge(read('wording').drop(columns=['group','scenario','discrepancy','direction_hit']),on=ids)
sheet('재추출과 구별','실험 2   /   관계 조정에 쓴 두 행동의 결합 비율까지 맞춘 후 비교','세 조건을 만족한 Type 1을 이번 생성의 두 행동 조합 비중에 맞춰 가중했다. 필요한 칸에 표본이 없으면 공란이다. 가린 실측 20명 이상만 표시했다.',w[w.correct.notna()],[D,G,S,num('train_hits','학습 관측 수'),num('held_hits','가린 실측 수'),txt('z_label','추가 행동',24),pct('held_rate','실측 비율'),pct('matched_rate','같은 조건 Type 1'),pct('balanced','두 행동까지 보정'),pct('generated_rate','이번 생성'),num('min_control','보정 칸 최소 표본'),pct('balanced_error','보정 절대오차'),pct('generated_error','이번 생성 절대오차')])
sheet('관측 여부별 비교','실험 2   /   학습에서 미관측인 조건과 관측된 조건','같은 수의 비교는 가린 실측이 있는 제안별 평균이다. 추가 행동 오차는 실측 20명 이상이면서 두 행동의 모든 필요 조합을 맞출 수 있는 제안끼리만 비교했다.',read('strata'),[D,txt('subset','학습표 기준'),num('total','생성 제안 수'),num('confirmed','가린 실측 확인'),num('controls','기본 합성 확인'),num('model_judged','관계 평가 수'),num('model_correct','관계 방향 적중'),num('judged','별도 예측 평가 수'),num('correct','별도 예측 적중'),pct('matched_equal_coverage','동수 재추출 복원율'),pct('ours_equal_coverage','동수 이번 복원율'),dec('matched_equal_pair','동수 재추출 TVD'),dec('ours_equal_pair','동수 이번 TVD'),num('balanced_n','보정 비교 수'),pct('matched_error','같은 조건 오차'),pct('balanced_error','보정 오차'),pct('generated_error','이번 생성 오차')])
sheet('상황과 조건의 차이','사후 점검   /   통계로 추가한 맥락을 빼면 상황의 단서는 학습에 있었나','단서와 추가 점검 조건만 남긴 근사치이며 상황 전체를 측정하지 못한다. Credit 단서는 지정 월이 아니라 표시 기간 중 한 번이라도 해당한 경우다.',read('narrative'),[D,G,txt('situation','모델이 제안한 원문',50),txt('anchor','제안 단서',24),txt('additional','설명에서 추가로 점검한 부분',38),num('train','학습 행'),num('anchor_train','단서만 학습'),num('detail_train','단서와 추가 점검 학습'),num('detail_held','단서와 추가 점검 실측'),S,num('context_train','세 조건 학습'),num('context_held','세 조건 실측'),num('strict_held','세 조건과 추가 점검 실측')])
book.close()
