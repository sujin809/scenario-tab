"""Build the aggregate comparison workbook. Rows are analyses, never individual people."""
import pandas as pd
import numpy as np
from pathlib import Path
import xlsxwriter, unicodedata
from openpyxl import load_workbook

HERE=Path(__file__).resolve().parent
def read(n):return pd.read_csv(HERE/'results'/f'{n}.csv')
bookpath=HERE/'SJDS_tables.xlsx'
wb=xlsxwriter.Workbook(bookpath,{'strings_to_formulas':False,'strings_to_urls':False})
def fmt(**kw):return wb.add_format({'font_name':'맑은 고딕','font_size':10,'valign':'vcenter',**kw})
heading=fmt(bold=True,font_color='white',bg_color='#142840',font_size=15,indent=1)
blurb=fmt(font_color='#26445C',bg_color='#EDF4F8',text_wrap=True,indent=1)
header=fmt(bold=True,font_color='white',bg_color='#006B64',text_wrap=True,align='center')
sheets={}
formats={}
def cells(kind,dark):
    if (kind,dark) not in formats:
        f={'bg_color':'#ECF6F5' if dark else '#FFFFFF','font_color':'#142840','text_wrap':True}
        if kind in ['%','d','f','p','a']:f.update(num_format={'%':'0.00%','d':'#,##0','f':'0.0000','p':'0.000000','a':'#,##0.0'}[kind],align='right',indent=1)
        formats[kind,dark]=fmt(**f)
    return formats[kind,dark]
def tab(name,summary,frame,spec,freeze=2,tall=35):
    ws=wb.add_worksheet(name)
    sheets[name]=len(frame)
    ws.hide_gridlines(2);ws.set_zoom(85);ws.set_landscape();ws.fit_to_pages(1,0);ws.repeat_rows(0,3)
    ws.set_tab_color('#02796E' if len(sheets)<7 else '#3B6D99')
    ws.freeze_panes(4,freeze)
    end=len(spec)-1
    ws.merge_range(0,0,0,end,name,heading);ws.set_row(0,35)
    ws.merge_range(1,0,1,end,summary,blurb);ws.set_row(1,37);ws.set_row(2,5)
    ws.set_row(3,37)
    for j,(key,label,width,kind) in enumerate(spec):
        ws.set_column(j,j,width)
        ws.write(3,j,label,header)
    for i,(_,row) in enumerate(frame.iterrows()):
        ws.set_row(i+4,tall)
        for j,(key,label,width,kind) in enumerate(spec):
            val=row[key]
            ws.write(i+4,j,None if pd.isna(val) else val,cells(kind,i%2))
    ws.autofilter(3,0,len(frame)+3,end)

def spec(s):
    return [tuple([k,v,int(w),kind]) for x in s.split('|') for k,v,w,kind in [x.split('/')]]
key=spec('dataset/데이터셋/14/t|group/학습에서 가린 집단/32/t')
plan=spec('scenario/제안한 집단의 세 조건/45/t')
rank=spec('rank/사전 순위/12/d')
arm=spec('arm/방법/21/t')
base=read('primary')
mix=read('separation')
u=read('utility_primary')
test=read('forecast')
test['forecast']=test.forecast.map({'higher':'높음','lower':'낮음'})
task=spec('scope/과제 범위/14/t|task/예측 과제/39/t|eligible/대상/13/d|positive/양성/13/d')
tab('01 기본 생성','기존 1만 행 실험의 측정값을 유지했다. Ours는 Adaptive DAG다. C2ST는 0.5에 가까울수록 판별이 어렵다.',read('benchmark'),
spec('dataset/표/18/t|method/방법/18/t|n/합성 행 수/16/d|eval_n/평가 수/16/d|pair/Pairwise TVD ↓/20/f|c2st/C2ST/16/f|auc/AUC ↑/16/f|f1/F1 ↑/16/f'))
tab('02 조건의 관측 여부','학습과 가린 실측, 기본 합성 9천 행, 독립적으로 더 생성한 9만 행에서 같은 조건을 셌다. 빈도가 0이어도 그 집단이 원리상 불가능하다고 단정할 수 없다.',base,key+plan+spec('status/관측 결과/34/t|training/학습 전체/15/d|train_hits/학습 일치/15/d|held/가린 전체/15/d|held_hits/가린 실측 일치/16/d|basic_hits/Type 1 9천 행 중/19/d|reference_hits/Type 1 추가 9만 행 중/21/d|reference_unique/추가 일치 행 중 원래 열 기준 고유 행/22/d'))
tab('03 가린 집단 전체','사전 1순위 세 반복 평균이다. 직전에는 기본 합성표 일부만 변경했고, 이번에는 전부 가설을 따르는 집단을 생성했다. 재추출은 조건이 일치하는 기본 합성 행을 복원추출했다.',base,key+plan+spec('basic_coverage/기본 커버리지/17/%|last_coverage/직전 커버리지/17/%|resample_coverage/재추출 커버리지/17/%|coverage/이번 커버리지/17/%|basic_precision/기본 정밀도/17/%|last_precision/직전 정밀도/17/%|resample_precision/재추출 정밀도/17/%|precision/이번 정밀도/17/%|last_scenario/직전 제안 조건/45/t'))
tab('04 같은 조건의 실측','두 표에서 세 조건을 모두 만족하고 거리와 소속 기준도 통과한 실측 수와 해당 실측 대비 비율이다. 실측 해당자가 없으면 빈칸이다. 시드별 3천 행 기준이다.',base,key+plan+spec('held_hits/해당 실측/15/d|basic_target_hits/기본 복원 수/16/a|resample_target_hits/재추출 복원 수/16/a|target_hits/이번 복원 수/16/a|basic_target_coverage/기본 복원율/16/%|resample_target_coverage/재추출 복원율/17/%|target_coverage/이번 복원율/16/%|resample_target_precision/재추출 정밀도/16/%|target_precision/이번 정밀도/16/%'))
tab('05 같은 표본 수 비교','유형별 원본 행 번호를 중복 추출하지 않고 같은 수로 비교했다. 한 번에 3천 행과 조건에 맞는 Type 1 수 중 작은 값이다. 각 시드에서 10회 평균했다.',base,key+plan+spec('held_hits/실측 해당자/15/d|equal_n/비교 행 수/15/d|equal_basic_target_coverage/조건 일치 기본 복원율/20/%|equal_target_coverage/이번 복원율/16/%|equal_basic_target_precision/조건 일치 기본 정밀도/21/%|equal_target_precision/이번 정밀도/16/%|equal_basic_target_pair/조건 일치 기본 미지정 쌍 TVD/21/f|equal_target_pair/이번 미지정 쌍 TVD/20/f|equal_basic_unique/조건 일치 기본 고유 비율/20/%|equal_unique/이번 고유 비율/17/%'))
tab('06 추가로 도달한 영역','원특성에서 조건을 만족하는 실측에 가까운 Type 1 이웃을 찾았다. 기본 생성에는 소속 과반 요건도 면제했다. 유한 표본에서 도달한 범위로 한정한다.',base,key+plan+spec('held_hits/실측 해당자/15/d|target_hits/이번 복원 수/16/a|reachable_9000/기본 9천 행 도달/19/d|reachable_99000/기본 9만 9천 행 도달/20/d|same_condition_99000/기본에서 조건도 같은 경우 도달/23/d|additional_9000/기본 9천 행 밖 추가 복원/20/a|additional_99000/기본 9만 9천 행 밖 추가 복원/22/a|additional_exact_99000/조건 일치 기본 9만 9천 행 밖 추가 복원/24/a'))
tab('07 UMAP과 원특성 분리','혼합도는 다른 유형인 최근접 이웃의 비율을 두 배 한 값이다. 0이면 분리, 1 부근이면 혼합이다. 시드 101 기준이다. 판별 AUC는 조건 열과 정답 등을 뺀 열로 계산했다.',mix,key+plan+spec('comparison/비교/36/t|umap_mix/UMAP 혼합도/19/f|feature_mix/원특성 혼합도/19/f|unforced_auc/미지정 열 판별 AUC/22/f'))
tab('08 분포와 다양성','가린 전체 집단 대비 세 조건 열을 뺀 분포 차이와 합성표 내부의 특성 고유 비율이다. 거리는 두 행 간 평균 원특성 거리다.',base,key+plan+spec('basic_pair/기본 쌍 TVD/16/f|resample_pair/재추출 쌍 TVD/17/f|pair/이번 쌍 TVD/17/f|basic_unique/기본 고유 비율/16/%|resample_unique/재추출 고유 비율/17/%|unique/이번 고유 비율/16/%|basic_distance/기본 거리/14/f|distance/이번 거리/14/f|real_distance/실측 거리/14/f'))
tab('09 강제하지 않은 행동','가린 실측에서 세 조건을 만족하는 행만 평가했다. 1은 방향 일치, 0은 불일치다. 해당자가 없으면 비워 둔다. 생성 비율과 오차는 세 시드 평균이다.',test,key+rank+plan+arm+spec('check/추가 행동/34/t|forecast/예상 방향/13/t|held_hits/해당 실측/14/d|training_rate/학습 전체/15/%|held_rate/가린 해당자/16/%|generated_rate/생성 비율/15/%|forecast_correct/실측 방향 일치/16/d|absolute_error/절대 오차/15/%'))
tab('10 예측 상위 100명','실측만 사용한 경우와 같은 수를 추가한 네 가지 방법을 비교했다. 구간은 Type 2에서 Type 1을 뺀 95% 범위다. 추가 수가 0이면 증강할 적격 행이 없었다.',u.sort_values(['scope','dataset','fold'],ascending=[False,True,True]),key+task+spec('add_min/추가 수 최소/15/d|add_max/추가 수 최대/15/d|real_hits/실측만/13/d|repeat_hits/실측 재추출/15/d|basic_hits/Type 1/13/d|matched_hits/조건 일치 재추출/19/d|hits/Type 2/14/d|type1_lo/하한/13/a|type1_hi/상한/13/a'))
tab('11 예측 전체 결과','사전 순위 1이 주결과다. 각 순위에서 따로 행 수를 맞췄다. 실측 행만 짝지어 2천 번 재표집했다. 표본이 일치하는 기본 합성과의 구간도 제공한다.',read('utility'),key+rank+task+arm+spec('add_min/추가 최소/14/d|add_max/추가 최대/14/d|hits/상위 100명 적중/16/d|auc/AUC/15/f|average_precision/평균 정밀도/16/f|type1_lo/기본 대비 하한/15/a|type1_hi/기본 대비 상한/15/a|matched_lo/조건 일치 대비 하한/19/a|matched_hi/조건 일치 대비 상한/19/a'))
tab('12 모든 가설','GPT가 제안한 상황과 실패 가능성 원문이다. 수치 조건과 서술이 다르면 세 조건을 우선했다. 세 조건을 선택한 뒤에 결과를 평가했다.',read('support').merge(read('splits')[['dataset','fold','group']],on=['dataset','fold']),key+rank+plan+spec('train_hits/학습 해당 수/14/d|reference_hits/기본 추가 9만 행 중/17/d|hypothesis_ko/상황 가설/60/t|risk_ko/실패 가능성/62/t'),tall=66)
tab('13 모든 가설의 복원','3개 시드 평균이며 제안에 따라 기본 생성에 적용하는 조건도 달라진다.',read('means'),key+rank+plan+arm+spec('held_hits/가린 실측 해당 수/19/d|coverage/전체 커버리지/16/%|precision/전체 정밀도/16/%|target_hits/조건 실측 복원 수/18/a|target_coverage/조건 복원율/16/%|pair/쌍 TVD/15/f|target_pair/조건 쌍 TVD/16/f|unique/고유 비율/15/%'))
tab('14 생성 통과율','조건을 충족하고 행 검사를 통과한 후보 중 처음 3천 행을 사용했다. 일부 후보가 적어 많은 시도가 필요한 경우가 있었다.',read('gen').merge(read('splits')[['dataset','fold','group']],on=['dataset','fold']),key+rank+plan+spec('seed/시드/12/d|proposed/후보 수/16/d|eligible/유효 행 수/16/d|generated/최종 수/15/d|backoff_nodes/조건부 추출 후 보조 분포 사용 노드 수/26/d'))
tab('15 원본 일치 검사','정답을 포함한 모든 생성 열의 값이 실측과 같은 행을 센다. 학습에서 가린 실측과의 일치도 포함한다. 마지막 두 열은 정답을 제외한 일치와 합성표 내부 반복이다.',read('collisions'),key+arm+spec('rank/순위 0은 기본/14/d|seed/시드/11/d|columns/생성 열 수/13/d|rows/행 수/14/d|train/학습과 일치/15/d|hidden/가린 실측과 일치/18/d|any_real/원본 전체 일치/17/d|any_no_label/정답 없이 일치/17/d|within_duplicates/표 내부 추가 중복/20/d'))
tab('16 전달용 표 검사','모델 평가를 마친 뒤 정답 이외의 열이 실측과 같은 행 및 각 파일 내 중복을 제거했다. 부족한 수를 같은 생성기로 채워 저장하고 다시 비교했다.',read('delivery'),key+rank+plan+spec('seed/시드/11/d|removed_real/정답 없이 실측 일치 제거/18/d|removed_repeat/파일 내 추가 반복 제거/19/d|refilled/새로 채운 수/16/d|rows/최종 수/14/d|real_matches/전 열 실측 일치/17/d|feature_matches/정답 없이 일치/17/d|within_table_duplicates/파일 내 중복/17/d'))
tab('17 처리 전후 참고','사전 1순위 결과다. 전달용은 가린 실측까지 참고한 사후 처리본이다. 독립 평가와 논문 주결과에는 사용하지 않는다.',read('sensitivity'),key+arm+spec('seed/시드/11/d|feature_matches/입력 특성 일치/18/d|kept/일치 제외 후 수/17/d|coverage/전체 커버리지/18/%|precision/정밀도/16/%|excluded_coverage/일치 행을 제외한 전체 커버리지/23/%|excluded_target_coverage/일치 행을 제외한 조건 복원율/23/%'))
wb.close()
w=load_workbook(bookpath,read_only=True)
assert w.sheetnames==list(sheets) and all(w[k].max_row==v+4 for k,v in sheets.items())
w.close()
print(sheets)
