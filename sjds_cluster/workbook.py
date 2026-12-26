"""Create a compact evidence workbook from frozen, fold-level aggregate files."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.page import PageMargins

base,out=map(Path,sys.argv[1:3])
data={'adult':'Adult','default':'Credit','shoppers':'Shoppers'}
def read(n):
    frames=[]
    for name,code in data.items():
        x=pd.read_csv(base/name/(n+'.csv'))
        x.insert(0,'data',code)
        frames.append(x)
    return pd.concat(frames,ignore_index=True)
book=Workbook()
book.remove(book.active)
def sheet(key,title,note,frame,fields,heads,widths,percent=(),dec=(),mark=None,height=26):
    w=book.create_sheet(key)
    w.sheet_properties.pageSetUpPr.fitToPage=True
    w.page_setup.orientation='landscape'
    w.page_setup.paperSize=w.PAPERSIZE_A3
    w.page_setup.fitToWidth=1
    w.page_setup.fitToHeight=0
    w.sheet_view.showGridLines=False
    w.sheet_view.zoomScale=85
    w.sheet_properties.tabColor='147D78'
    w.freeze_panes='C5'
    w.print_title_rows='1:4'
    w.page_margins=PageMargins(left=.3,right=.3,top=.4,bottom=.4)
    for i,j in enumerate(widths,1):w.column_dimensions[get_column_letter(i)].width=j
    def cell(r,j,v,fill,font,bold=False,sz=11,al='left'):
        a=w.cell(r,j,v)
        a.fill=PatternFill('solid',fgColor=fill)
        a.font=Font(name="Malgun Gothic",size=sz,color=font,bold=bold)
        a.alignment=Alignment(horizontal=al,vertical="center",wrap_text=True,indent=1)
        return a
    for r,v in [(1,title),(2,note)]:
        w.merge_cells(start_row=r,start_column=1,end_row=r,end_column=len(widths))
        cell(r,1,v,'092E50' if r==1 else 'E6F2F5','FFFFFF' if r==1 else '32506A',r==1,15 if r==1 else 11)
        w.row_dimensions[r].height=39 if r==1 else 55
    w.row_dimensions[3].height=4
    w.row_dimensions[4].height=36
    assert len(heads)==len(fields)==len(widths)
    for i,j in enumerate(heads,1):cell(4,i,j,'145678','FFFFFF',True,10)
    for r,(_,row) in enumerate(frame.iterrows(),5):
        w.row_dimensions[r].height=height
        high=mark is not None and mark(row)
        for j,k in enumerate(fields,1):
            val=row[k]
            if pd.isna(val):val='—'
            if isinstance(val,np.generic):val=val.item()
            isnum=isinstance(val,(int,float))
            b=cell(r,j,val,'D9F3EF' if high else 'F0F5FA' if r%2 else 'FFFFFF','006C62' if high else '193950',high,10,'right' if isnum else 'left')
            if isnum:
                b.number_format='0.00%' if k in percent else '0.0000' if k in dec else '#,##0'
    w.auto_filter.ref=f'A4:{get_column_letter(len(widths))}{4+len(frame)}'
geo=read('geometry')
stats=read('support')
sensitivity=read('sensitivity')
tasks=read('tasks')
assert (stats.any_T2==sensitivity.m20).all()
assert len(geo)==40 and len(tasks)==95 and len(stats)==15
summ=tasks.groupby(['data','task','arm'],sort=False).agg(auc=('auc','mean'),delta=('delta_auc','mean'),ap=('ap','mean'),brier=('brier','mean'),wins=('delta_auc',lambda v:int((v>0).sum())),low=('auc','min'),high=('auc','max')).reset_index()
summ.to_csv(base/'means.csv',index=False)
sheet('효용 요약','학습에서 빠진 집단의 예측 효용  /  다섯 집단 단순 평균',
      'raw는 실제 학습표만, resample은 복원 추출한 실제 1,200행 추가, T1~T3는 각 유형 1,200행 추가다. admin_per_page는 관리 페이지를 방문한 세션만 평가한다. 개선 횟수는 raw 대비 양의 AUC 차이를 보인 집단 수다. 단일 시드의 탐색 결과다.',
      summ,['data','task','arm','auc','delta','wins','low','high','ap','brier'],
      ['데이터셋','예측 과업','추가 데이터','평균 AUC','Δ AUC','개선 횟수','최소 AUC','최대 AUC','평균 AP','Brier ↓'],[16,24,17,15,14,13,14,14,14,15],dec=['auc','delta','low','high','ap','brier'],mark=lambda r:r.arm=='raw')
prof=read('descriptions')
sheet('집단 설명','클러스터별 대표 규칙  /  평가용 실측 집단',
      '깊이 3의 설명용 트리에서 F1이 가장 큰 한 경로를 골랐다. 정밀도와 재현율은 군집을 정의한 동일 표에서 계산한 기술 통계다. Credit의 full과 activity는 6개월 중 전액 상환한 달과 청구액이 양수인 달의 수다. util과 paid는 월별 청구액 및 납부액의 중앙값을 각각 한도로 나눈 값이다.',
      prof,['data','cluster','n','rule','precision','recall','f1'],['데이터셋','집단','실측 행','대표 조건','정밀도','재현율','F1'],[15,10,13,89,15,15,14],['precision','recall','f1'],height=42)
sheet('분할 안정성','평가용 군집의 안정성  /  K = 3~8',
      '각 K에서 80%씩 4회 재표집해 군집을 다시 적합하고 전체 배정의 ARI를 계산했다. 실루엣은 같은 실측 행 2,500개에서 계산했다. 녹색은 예시로 정한 K=5다.',
      read('stability'),['data','k','ari','ari_min','silhouette','min_share'],['데이터셋','집단 수 K','평균 ARI','최소 ARI','실루엣','최소 집단 비중'],[19,16,17,18,18,20],['min_share'],['ari','ari_min','silhouette'],lambda r:r.k==5)
sheet('조건 일치','숨긴 실측 행이 조건 자체를 충족하는가',
      'T2 후보 수는 세 쌍이 각각 20건 이상인 학습 미관측 조합 수다. 후보 전체와 채택 3건은 하나 이상의 카드에 일치한 숨긴 행 수다. T3 상한 초과는 해당 축의 학습 최댓값을 넘은 행, 구간 일치는 제안한 범위 내부의 행 수다. 조건 일치가 집단 도달을 보장하지 않는다.',
      stats,['data','group','train_n','test_n','positive','unseen_categorical','n_T2','any_T2','chosen_T2','axis','train_max','over_max','in_T3'],
      ['데이터셋','숨긴 C','학습 행','평가 행','양성률','새 범주 포함','T2 후보 수','후보 전체 일치','채택 3건 일치','T3 축','학습 상한','상한 초과','구간 일치'],[16,11,13,13,12,14,14,16,16,21,14,13,13],['positive'])
sheet('지지 건수','Type 2 후보로 표현 가능한 숨긴 행 수',
      '고정한 조건 열 목록 안에서 세 조건이 함께 관측되지 않았고 모든 쌍이 최소 m건인 후보 중 하나 이상을 만족한 숨긴 행 수다. 생성과 분리한 사후 진단이다. m=20만 실제 생성에 사용했다.',
      sensitivity,['data','group','n','m5','m10','m20','m50'],['데이터셋','숨긴 C','평가 행','m = 5','m = 10','m = 20','m = 50'],[18,14,16,16,16,16,16])
sheet('분포 복원','같은 생성량에서의 도달률과 포괄률',
      '도달률은 합성 행 중 숨긴 군집에 배정된 비율이다. 포괄률은 숨긴 실측 행 중 그 군집으로 배정된 합성 행이 5번째 실측 이웃 거리 안에 있는 비율이다. C는 전체 X로 고정한 평가용 군집이다. 위반 수는 선언한 검증 규칙에 한정한다.',
      geo,['data','group','kind','n','unique','hits','hit','covered','coverage','violations'],
      ['데이터셋','숨긴 C','유형','생성 행','고유 행','도달 행','도달률','포괄 행','포괄률','규칙 위반'],[17,11,10,13,13,13,14,13,14,14],['hit','coverage'])
sheet('과업별 결과','집단별 예측 결과  /  ExtraTrees 64개',
      'income, default, Revenue는 원래 이진 타깃이다. Shoppers에서 PageValues를 제외했다. admin_per_page는 관리 페이지 방문 세션에서 페이지당 관리 시간이 학습 중앙값보다 긴지를 예측한다. 시간과 이탈률 열은 제외했다. 이 보조 과업에는 사용할 수 있는 추가 행 수가 다르다.',
      tasks,['data','group','task','arm','train','added','n','positive','threshold','auc','delta_auc','ap','brier'],
      ['데이터셋','숨긴 C','과업','추가 데이터','학습 행','추가 행','평가 행','양성 수','시간 기준','AUC','Δ AUC','AP','Brier ↓'],[15,11,24,16,12,12,12,12,14,13,13,13,13],dec=['threshold','auc','delta_auc','ap','brier'],mark=lambda r:r.arm=='raw')
sheet('T2 카드','Type 2 시나리오 45개  /  학습 전용 자동 선정',
      '각 카드에서 400행을 생성했다. AB, AC, BC는 제시한 조건 순서대로 각 쌍이 일치하는 학습 행 수다. 순위 점수에는 학습 집단의 차이와 최소 쌍 빈도를 사용했다. 숨긴 행 일치는 생성 후에만 집계했다.',
      read('cards'),['data','group','card','rule','ab','ac','bc','train_exact','test_exact','score'],
      ['데이터셋','숨긴 C','카드','조건','AB','AC','BC','학습 일치','숨긴 행 일치','순위 점수'],[15,11,10,75,10,10,10,14,14,13],dec=['score'],height=44)
discovery=read('context')
assert (stats.test_n==discovery.n).all()
discovery['before']=stats.chosen_T2
sheet('구간 탐색','사후 탐색  /  군집을 설명한 특성에서 조합 제안',
      '집단을 설명한 열을 사용했다. 고유값 9개 이상인 수치는 학습 사분위 구간으로 바꿨다. 처음과 같은 순위식으로 열 구성이 다른 최대 3개를 뽑았다. 일치는 숨긴 실측 행 중 하나 이상의 조건을 만족한 수다. 기존과 조건 열 및 구간 폭이 다르다.',
      discovery,['data','group','n','pool','selected','any_match','before','chosen_match'],
      ['데이터셋','집단','실측 행','새 후보 수','채택 수','새 후보 전체 일치','기존 채택 일치','새 채택 일치'],[16,12,15,15,12,21,20,19])
def follow(name):
    return pd.concat([pd.read_csv(base/'default'/f'C{i}'/(name+'.csv')) for i in range(1,6)],ignore_index=True)
extra=follow('context_eval')
assert (extra.matched.values==discovery[discovery.data=='Credit'].chosen_match.values).all()
sheet('Credit 구간 생성','Credit 후속 탐색  /  조건 검증을 통과한 행과 숨긴 집단의 예측 성능',
      '선택 카드마다 12,000행을 제안하고 세 조건을 모두 만족한 행을 모아 최대 1,200행을 추출했다. C1과 C2는 예산을 채우지 못했다. Δ AUC는 해당 집단의 실측 학습표 단독 대비 변화다. 탐색 실험으로 기존 생성과 계산량이 다르다.',
      extra,['group','matched','proposals','accepted','n','hits','hit','covered','coverage','raw','auc','delta','ap','brier'],
      ['집단','실측 일치','제안 행','통과 행','최종 합성','도달 행','도달률','포괄 행','포괄률','실측 AUC','추가 AUC','Δ AUC','AP','Brier ↓'],
      [10,15,13,13,14,12,13,13,13,15,15,14,12,12],['hit','coverage'],['raw','auc','delta','ap','brier'],lambda r:r.group==5)
cases=follow('condition_eval')
import json
def rule(row):
    reg=json.loads((base/'default'/f'context_{int(row.group)}.json').read_text())
    c=reg['selected'][int(row.card)-1]['conditions']
    fmt=[]
    for k,j in c.items():
        if k in reg['cuts']:
            edges=reg['cuts'][k]
            fmt.append(f"{k} ∈ "+('(' if j else '[')+f"{edges[j]:.7g}, {edges[j+1]:.7g}]")
        else:fmt.append(f"{k} = {j}")
    return '  &  '.join(fmt)
cases['rule']=cases.apply(rule,axis=1)
cases['gap']=cases.syn_rate-cases.real_rate
sheet('Credit 조건별 진단','Credit 후속 탐색  /  동일 조건에서의 다음 달 연체율',
      '실측은 숨긴 집단에서 해당 카드의 조건을 만족하는 고객이다. 한 사람이 여러 조건에 맞을 수 있다. 합성은 해당 카드에서 채택된 행이다. 실측 또는 합성이 없으면 비율 차이를 표시하지 않는다. 구간 경계는 표시용 반올림이다.',
      cases,['group','card','rule','matched','n','real_rate','syn_rate','gap'],
      ['집단','카드','학습 조건','실측 수','합성 수','실측 연체율','합성 연체율','합성 − 실측'],[11,10,83,14,14,16,16,16],['real_rate','syn_rate','gap'],mark=lambda r:r.group==5 and r.card==1,height=38)
file=out/'SJDS_LOCO_Audit.xlsx'
book.save(file)
assert len(load_workbook(file).sheetnames)==11
print(summ.round(4).to_string(index=False))
