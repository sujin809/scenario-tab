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
        if kind in ['%','d','f','p']:f.update(num_format={'%':'0.00%','d':'#,##0','f':'0.0000','p':'0.000000'}[kind],align='right',indent=1)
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
plan=spec('rank/제안 순위/11/d|scenario/더 자주 생성한 조건/38/t')
d=read('means')
a=d[d.arm.eq('Type 2')].copy()
base=d[d.arm.eq('Type 1')].set_index(['dataset','fold','rank'])
for k in ['coverage','precision','event','pair_tvd','unique','response','focused','conditional_tvd']:
    a['base_'+k]=base.loc[a.set_index(['dataset','fold','rank']).index,k].to_numpy()
a['gain']=a.coverage-a.base_coverage
a['posthoc']=a.groupby(['dataset','fold']).coverage.transform('max')
first=a[a['rank']==1].copy()
comp=spec('base_coverage/Type 1 커버리지/15/%|coverage/Type 2 커버리지/15/%|gain/커버리지 차이/15/%|base_precision/Type 1 정밀도/15/%|precision/Type 2 정밀도/15/%|base_pair_tvd/Type 1 미지정 쌍 TVD/16/f|pair_tvd/Type 2 미지정 쌍 TVD/16/f')
tab('01 복원 핵심 결과','각 줄은 한 집단 전체를 가린 실험이다. Type 2는 평가 전 1순위다. 커버리지 차이는 비율의 차이다. 사후 최고는 정답 확인 뒤 선택한 참고값이다.',
    first,key+spec('held/가린 행 수/13/d|scenario/사전 1순위 제안/38/t')+comp+spec('posthoc/사후 최고 커버리지/17/%'))
b=read('benchmark').replace({'archive':'기존 기록','rerun':'재실행'})
tab('02 기존 생성 성능','같은 과거 벤치마크 분할에서 Adaptive DAG를 다시 실행했다. C2ST는 0.5에 가까울수록 좋다. GReaT*는 미세조정을 생략한 변형이다.',
    b,spec('dataset/데이터셋/15/t|method/생성 방법/27/t|source/근거/16/t|n/합성 행/14/d|eval_n/실측 평가 행/15/d|pair/Pairwise TVD ↓/18/f|c2st/C2ST/16/f|auc/AUC ↑/16/f|f1/F1 ↑/15/f|copy/학습 행 완전 일치율/20/%'),tall=25)
tab('03 실측 집단','실제 행을 UMAP에서 묶은 뒤 특징을 요약했다. Credit의 상태 비율과 사용률은 4~8월 고객과 월을 합쳐 계산했다. 이 설명은 LLM에 전달하지 않았다.',
    read('splits'),key+spec('training/학습 행/14/d|held/평가 행/14/d|description/가린 집단의 실측 특성/98/t'))
tab('04 제안별 복원','세 가설 모두 같은 Type 1과 비교한다. 가설에 따라 미지정 변수의 집합이 다르므로 같은 줄의 두 TVD를 비교한다.',
    a,key+plan+comp+spec('base_focused/Type 1 조건 충족 행 커버리지/19/%|focused/Type 2 조건 충족 행 커버리지/19/%'))
tab('05 가설과 관측 근거','근거 문장은 모델의 원응답으로 사실 여부를 보증하지 않는다. 학습 집계에서 직접 계산한 조건부 비율을 함께 확인한다. Credit의 기회는 연속된 월 쌍이다.',
    read('scenarios').replace({'higher':'높음','lower':'낮음'}),key+plan+spec('support/조건 충족 학습 행/17/d|opportunities/앞 조건 충족 기회/18/d|joint/둘 다 충족한 기회/18/d|training_given/앞 조건일 때 뒤 행동/18/%|training_without/앞 조건이 아닐 때 뒤 행동/20/%|forecast/추가 사건 예측 방향/17/t|reason_ko/GPT 제안 이유 원문/75/t'),tall=61)
tab('06 신규성과 다양성','추가 사건은 양의 자본이득, 8월 무납부, 상품 체류시간이 학습 중앙값을 넘는 경우다. 고유 비율은 동일한 평가 특성을 한 번씩 센 비율이다.',
    a,key+plan+spec('base_event/기존 조건 충족률/15/%|event/가설 조건 충족률/15/%|held_event/실측 평가 조건 충족률/17/%|base_response/기존 조건부 행동률/18/%|response/가설 조건부 행동률/18/%|base_unique/기존 고유 비율/15/%|unique/가설 고유 비율/15/%|distance/가설 평균 거리/14/f|real_distance/실측 평균 거리/14/f|base_conditional_tvd/기존 조건부 TVD/17/f|conditional_tvd/가설 조건부 TVD/17/f|common/공통 범위 비율/15/%|matched_real_extra/비중을 맞춘 실측의 추가 사건/21/%|matched_extra/공통 범위 가설의 추가 사건/19/%|held_extra/가린 전체 집단의 추가 사건/20/%'))
tab('07 추가 사건 검정','첫 반복의 Type 2와 독립 난수의 Type 1에서 조건별 비율을 비교했다. p값 45개를 Holm 방식으로 보정했다. 모델과 가설을 고정한 탐색 진단이다.',
    read('test'),key+plan+spec('conditional_difference/추가 사건 비율 차이/21/%|overlap/공통 범위/17/%|p/무작위화 p/17/p|holm/보정 p/17/p'))
tab('08 조건 구성 맞춤','각 조건 조합의 수와 전체 행 수를 두 방법 사이에서 일치시킨 사후 점검이다. 시드별 10회씩 비복원 추출한 뒤 세 시드의 평균을 계산했다.',
    read('matched').groupby(['dataset','group','rank','scenario','arm'],sort=False,as_index=False)[['matched','coverage','precision']].mean(),
    key+plan+spec('arm/생성 방법/16/t|matched/평균 행 수/17/d|coverage/커버리지/17/%|precision/정밀도/17/%'))
u=read('utility')
for i,(label,v) in enumerate([('09 집단별 예측','집단별'),('10 전체 집단 예측','전체')]):
    tab(label,'각 방법에서 적격 추가 행 수를 일치시켰다. 세 반복의 예측 확률을 평균했다. 95% 구간은 같은 평가 행을 재표집했을 때 Type 1과의 적중 수 차이에 대한 구간이다.',
        u[u.scope==v],key+spec('task/예측 과제/36/t|arm/학습표 구성/23/t|training/실측 학습 수/15/d|eligible/실측 평가 수/15/d|positive/평가 양성 수/15/d|add_min/추가 최소/14/d|add_max/추가 최대/14/d|hits/상위 100명 적중 수/16/d|auc/AUC/14/f|average_precision/평균 정밀도/15/f|type1_lo/95% 구간 하한/14/f|type1_hi/95% 구간 상한/14/f'))
tab('11 분할 안정성','시드 1227과 303에서 얻은 다섯 집단 간의 조정 랜드 지수와 주 분할의 실루엣 계수다. 실루엣은 고정 표본 2,500행을 사용했다.',
    read('stability'),spec('dataset/표/22/t|ari/조정 랜드 지수/25/f|silhouette_umap/UMAP 공간 실루엣/35/f|silhouette_raw/투영 전 실루엣/35/f'),freeze=1)
wb.close()
r=load_workbook(bookpath,read_only=True)
assert r.sheetnames==list(sheets)
for sheet in r:
    assert sheet.max_row==sheets[sheet.title]+4
    assert not any(c.data_type=='f' for row in sheet for c in row)
print(sheets)
