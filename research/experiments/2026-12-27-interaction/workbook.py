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
key=spec('dataset/데이터셋/14/t|group/가린 실제 집단/32/t')
plan=spec('rank/제안 순위/11/d|scenario/세 가지 조건/43/t')
main=read('primary')
d=read('means')
sc=read('scenarios')
b=read('benchmark')
t=read('target')
u=read('utility_primary')
a=spec('arm/학습 또는 생성 방법/22/t')
task=spec('scope/평가 범위/12/t|task/예측 과제/39/t|eligible/평가 대상/14/d|positive/실제 양성/14/d')
tab('01 기본 생성 성능','Ours는 Adaptive DAG다. 지난 비교 실험의 1만 행 기준 측정값이다. 기존 분포 비교에만 사용한다. C2ST는 0.5에 가까울수록 좋다.',b,
spec('dataset/데이터셋/18/t|method/방법/20/t|n/합성 행 수/16/d|eval_n/평가 행 수/16/d|pair/Pairwise TVD ↓/21/f|c2st/C2ST/17/f|auc/AUC ↑/17/f|f1/F1 ↑/17/f'))
tab('02 가린 집단','집단을 만든 뒤 평가자가 기술한 특징이다. 제안과 생성에는 이 설명을 사용하지 않았다.',read('splits'),key+spec('training/학습 행 수/16/d|held/가린 행 수/16/d|description/실측 집단의 특징/82/t'))
tab('03 사전 1순위 복원','세 시드 평균이다. 기본은 Type 1, 이전은 두 사건의 오즈를 높인 방식, 개선안은 두 사건별 빈도를 유지하며 세 사건의 관계를 바꾼 방식이다.',main,
key+spec('scenario/사전 1순위 조건/46/t|baseline_coverage/기본 커버리지/16/%|previous_coverage/이전 커버리지/16/%|coverage/개선안 커버리지/17/%|baseline_precision/기본 정밀도/15/%|previous_precision/이전 정밀도/15/%|precision/개선안 정밀도/16/%|gained/새로 커버한 수/14/a|lost/놓친 수/14/a|net/순증/12/a|gained_from_target/새로 조건을 충족한 행이 커버한 신규 실측 수/24/a'))
tab('04 사전 조건과 실제 관측','학습과 가린 실측은 실제 행 수다. 기본과 개선안은 3천 행당 세 시드 평균이다. 조건 일치와 집단 전체 복원은 다르다.',main,key+spec('scenario/사전 1순위 조건/44/t|training/학습 전체/13/d|train_count/학습 조건 일치/15/d|held/가린 전체/14/d|held_count/가린 조건 일치/16/d|baseline_count/기본 조건 일치/16/a|count/개선안 조건 일치/16/a|changed/바뀐 행/14/a|held_event/가린 실측 내 비율/17/%|event/합성표 내 비율/17/%'))
tab('05 같은 조건의 실측 복원','추가 탐색이다. 합성 행과 실측 행 모두 조건을 충족하고 원특성 거리까지 가까운 경우만 센다. 실측이 0명이면 복원율은 비워 둔다. 새로 충족한 행은 개선안에 포함된다.',t,key+spec('scenario/사전 1순위 조건/43/t|seed/시드/10/d')+a+spec('held_count/실측 해당자/14/d|count/합성 해당자/15/d|hits/복원한 실측 수/16/d|share/실측 복원율/14/%|close/가까운 합성 수/17/d|precision/합성 정밀도/15/%|unique/서로 다른 특성 수/17/d|distance/내부 거리/14/f'))
tab('06 세 조건을 맞춘 비교','기본과 개선안의 여덟 가지 충족 상태별 행 수를 맞추고 10회 비교했다. 전체 집단에서 재측정했으며 공통으로 추출 가능한 행에 한정한다.',main,key+spec('scenario/사전 1순위 조건/43/t|matched_matched/공통 행 수/15/a|baseline_matched_coverage/기본 커버리지/17/%|matched_coverage/개선안 커버리지/17/%|baseline_matched_precision/기본 정밀도/17/%|matched_precision/개선안 정밀도/17/%|common/학습표까지 공통인 개선안 비율/22/%|baseline_conditional_tvd/기본 조건부 TVD/19/f|conditional_tvd/개선안 조건부 TVD/20/f'))
tab('07 미지정 변수와 다양성','사전 1순위다. 지정한 세 열과 예측 대상 등을 함께 제외하고 가린 실측과 비교한다. 고유 비율과 내부 거리는 전체 합성표에서 측정했다.',main,key+spec('scenario/사전 1순위 조건/43/t|baseline_single_tvd/기본 단일 TVD/16/f|single_tvd/개선안 단일 TVD/17/f|baseline_pair_tvd/기본 쌍 TVD/16/f|pair_tvd/개선안 쌍 TVD/16/f|baseline_unique/기본 고유 비율/16/%|unique/개선안 고유 비율/18/%|baseline_distance/기본 거리/14/f|distance/개선안 거리/14/f|real_distance/가린 실측 거리/15/f'))
tab('08 집단별 예측','상위 100명 중 양성 수를 센다. 차이의 95% 구간은 개선안에서 기본 합성 추가 결과를 뺀 값이다. 집단별 과제와 전체 과제는 분리한다.',u.sort_values(['scope','dataset','fold'],ascending=[False,True,True]),key+task+spec('real/실측만/13/d|resample/복원추출 추가/15/d|type1/기본 추가/14/d|old/이전 추가/14/d|hits/개선안 추가/14/d|type1_lo/구간 하한/14/a|type1_hi/구간 상한/14/a|add_min/추가 수 최소/14/d|add_max/추가 수 최대/14/d'))
tab('09 예측 성능 전체','모든 사전 제안을 함께 제시했다. 같은 과제와 시드에서는 각 방법이 같은 수의 행을 추가했다. 2순위와 3순위는 탐색용이다.',read('utility'),key+task+a+spec('hits/상위 100명 적중/15/d|auc/AUC/15/f|average_precision/평균 정밀도/16/f|real_lo/실측 대비 하한/16/a|real_hi/실측 대비 상한/16/a|type1_lo/기본 대비 하한/16/a|type1_hi/기본 대비 상한/16/a|previous_lo/이전 대비 하한/16/a|previous_hi/이전 대비 상한/16/a'))
sc['forecast']=sc.forecast.map({'higher':'더 높음','lower':'더 낮음'})
sc['correct']=sc.correct.map({1:'일치',0:'불일치'}).fillna('평가 불가')
tab('10 제안과 추가 예측','추가 사건은 양의 자본이득, 8월 무납부, 학습 중앙값보다 긴 상품 체류다. GPT의 설명은 검증 전 가설이며 구현은 세 조건을 기준으로 한다.',sc,key+plan+spec('train_count/학습 해당 수/14/d|held_count/가린 해당 수/14/d|forecast/예측 방향/14/t|reference/학습 전체/14/%|held_group_extra/가린 해당자/14/%|correct/방향 비교/14/t|situation_ko/GPT의 가설 원문/50/t|reason_ko/GPT의 근거 원문/73/t'),tall=72)
tab('11 모든 제안의 복원','각 제안과 동일한 세 열을 제외한 기본 생성기 결과를 함께 제시했다. 세 시드 평균이다.',d,key+plan+a+spec('coverage/커버리지/16/%|precision/정밀도/14/%|focused/조건 충족 행만의 전체 커버리지/20/%|pair_tvd/쌍 TVD/15/f|count/합성 해당 수/15/a|train_count/학습 해당 수/15/d|held_count/가린 해당 수/15/d|unique/고유 비율/15/%|distance/내부 거리/15/f'))
tab('12 행을 얼마나 바꿨나','세 조건의 동시 충족 수가 하나 늘면 총 네 행의 상태가 바뀐다. 실제 증가 수가 요청보다 작으면 교환할 수 있는 행이 부족했다.',read('gen').merge(read('splits')[['dataset','fold','group']],on=['dataset','fold']),key+plan+spec('seed/시드/11/d|gap/학습 기대 부족분/17/a|requested/요청 증가 수/15/d|moved/실제 증가 수/15/d|edited/변경한 행 수/15/d|before/기본 해당 수/16/d|after/개선안 해당 수/16/d'))
wb.close()
w=load_workbook(bookpath,read_only=True)
assert w.sheetnames==list(sheets)
assert all(w[k].max_row==v+4 for k,v in sheets.items())
w.close()
print(sheets)
