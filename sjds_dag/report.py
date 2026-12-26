"""Make the shareable benchmark workbook and charts using the audit files."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter as letter
from openpyxl.worksheet.dimensions import ColumnDimension
from openpyxl.worksheet.page import PageMargins

root,out=map(Path,sys.argv[1:3])
names=['Adult','Credit','Shoppers']
df=pd.read_csv(root/'benchmark.csv')
audit=pd.read_csv(root/'audit.csv')
cards=pd.read_csv(root/'card_audit.csv')
case=pd.read_csv(root/'Credit_r1_S11.csv')
navy,sea,ink,slate='102E49','00786F','16354D','466478'
pale='DCF3EF'
metrics=['pair','c2st','auc','f1']
def best(frame):
    return [frame[f].min() if f=='pair' else frame[f].max() if f!='c2st'
            else frame.loc[(frame[f]-.5).abs().idxmin(),f] for f in metrics]

def workbook():
    wb=Workbook()
    wb.remove(wb.active)
    def sheet(key,title,note,labels,widths,rows,fmts={},highlight=None,leaders=None):
        w=wb.create_sheet(key)
        w.sheet_view.showGridLines=False
        w.sheet_properties.pageSetUpPr.fitToPage=True
        w.page_setup.orientation='landscape'
        w.page_setup.paperSize=w.PAPERSIZE_A4
        w.page_setup.fitToWidth=1
        w.page_setup.fitToHeight=0 if len(rows)>30 else 1
        w.sheet_properties.tabColor=sea if highlight else navy
        w.freeze_panes='C5'
        w.print_title_rows='1:4'
        w.page_margins=PageMargins(left=.3,right=.3,top=.45,bottom=.45)
        for j,sz in enumerate(widths,1):w.column_dimensions[letter(j)].width=sz
        def setcell(i,j,v,bg,fg,bold=False,sz=11,align='left',fmt='General'):
            cell=w.cell(i,j,v)
            cell.fill=PatternFill('solid',fgColor=bg)
            cell.font=Font(name='Malgun Gothic',size=sz,bold=bold,color=fg)
            cell.alignment=Alignment(horizontal=align,vertical='center',wrap_text=True,indent=1 if align!='center' else 0)
            cell.number_format=fmt
        for i,msg in [(1,title),(2,note)]:
            w.merge_cells(start_row=i,start_column=1,end_row=i,end_column=len(labels))
            setcell(i,1,msg,navy if i==1 else 'EAF1F6','FFFFFF' if i==1 else slate,i==1,16 if i==1 else 11)
            w.row_dimensions[i].height=38 if i==1 else 44
        w.row_dimensions[3].height=5
        w.row_dimensions[4].height=32
        for j,x in enumerate(labels,1):setcell(4,j,x,navy,'FFFFFF',True,10,'center')
        for i,row in enumerate(rows,5):
            hi=highlight and highlight(row)
            w.row_dimensions[i].height=52 if key in ['카드별 검증','실험 조건'] else 25
            for j,v in enumerate(row,1):
                win=leaders and leaders(row,j)
                bg=sea if win else pale if hi else ('F2F6FA' if i%2 else 'FFFFFF')
                setcell(i,j,v,bg,'FFFFFF' if win else sea if hi else ink,bool(hi or win),10,
                        'right' if j in fmts else 'left',fmts.get(j,'General'))
        w.auto_filter.ref=f'A4:{letter(len(labels))}{4+len(rows)}'
        return w
    winners={n:best(df[df.dataset==n]) for n in names}
    rows=[[r.dataset,r.method,'이번 생성' if r.source=='new' else '기존 기록',r.n,r.eval_n,r.pair,r.c2st,r.auc,r.f1,r['copy']] for _,r in df.iterrows()]
    sheet('Type 1','SJDS   /   Type 1 생성 성능 비교',
          '진한 녹색은 데이터셋별 최선값이며 연녹색은 새 실험이다. C2ST는 0.5에 가까울수록 좋다. GReaT*는 미세조정 없이 제한 디코딩을 사용한 변형이다.',
          ['데이터셋','생성 방법','구분','합성 행','실제 평가 행','Pair TVD ↓','C2ST → 0.5','TSTR AUC ↑','TSTR F1 ↑','학습 행 일치율'],
          [16,27,15,13,16,15,16,16,15,18],rows,{4:'#,##0',5:'#,##0',**{j:'0.0000' for j in range(6,10)},10:'0.00%'},
          lambda r:r[2]=='이번 생성',lambda r,j:6<=j<=9 and r[j-1]==winners[r[0]][j-6])
    delta=[]
    for name in names:
        g=df[df.dataset==name].set_index('method')
        for old in ['S8','Method C','TabDDPM']:
            for col in metrics:
                v,w=g.loc['Adaptive DAG',col],g.loc[old,col]
                improved=abs(v-.5)<abs(w-.5) if col=='c2st' else v<w if col=='pair' else v>w
                delta.append([name,old,{'pair':'Pair TVD','c2st':'C2ST','auc':'TSTR AUC','f1':'TSTR F1'}[col],w,v,v-w,'개선' if improved else '동일' if v==w else '하락'])
    sheet('모델별 차이','Adaptive DAG와 기존 모델의 차이','차이는 이번 실험값에서 기존 모델의 값을 뺀 결과다. 단일 시드 비교이므로 수치 차이가 통계적으로 유의하다는 뜻은 아니다.',
          ['데이터셋','비교 대상','지표','기존 값','Adaptive DAG','차이','방향'],[18,20,22,16,21,17,15],delta,
          {4:'0.0000',5:'0.0000',6:'+0.0000;-0.0000;0.0000'},lambda r:r[-1]=='개선')
    sheet('생성 검증','세 유형의 합성표 검증','유형별 10,000행을 유지했다. 중복은 첫 출현 이후의 행 수이며 학습 일치율은 타깃까지 포함한 전체 행 기준이다. 양성의 정의는 실험 조건에 명시했다.',
          ['데이터셋','유형','카드 수','합성 행','고유 행','중복 행','학습 일치율','양성률','위반 행','학습 행','평가 행'],
          [16,13,11,13,13,13,16,14,11,13,13],[[a.dataset,f'Type {a.kind}',a.cards,a.n,a.unique,a.duplicate_rows,a.exact_train,a.positive,a.violations,a.real_train_n,a.real_test_n] for a in audit.itertuples()],
          {j:('0.00%' if j in [7,8] else '#,##0') for j in range(3,12)},lambda r:r[1]=='Type 1')
    sheet('카드별 검증','75개 시나리오 카드의 배정과 검증','참조 행 수는 Type 1에서 카드와 전체, Type 2에서 AB·AC·BC, Type 3에서 좁은 경계와 넓은 경계 순이다. Type 1은 선순위 카드와 겹치는 행을 제외한다.',
          ['데이터셋','유형','카드 ID','행 수','고유 행','양성률','참조 행 수','필수 조건','위반 행'],
          [15,12,14,11,12,12,23,78,11],[[a.dataset,f'Type {a.kind}',a.uid,a.n,a.unique,a.positive,a.ref_n,a.conditions,a.violations] for a in cards.itertuples()],
          {4:'#,##0',5:'#,##0',6:'0.00%',9:'#,##0'})
    sheet('Credit 예시','Credit   /   r1_S11 과거 연체 이력과 다음 달 채무불이행','최근 두 달 전액 상환한 카드에서 PAY_2~PAY_6 중 연체한 달 수를 센다. 학습 집계가 보정에 사용되므로 이 표는 집단 재현 여부를 확인하는 자료다.',
          ['출처','과거 연체 횟수','행 수','집단 비중','채무불이행률'],[24,24,18,22,25],case.values.tolist(),{3:'#,##0',4:'0.00%',5:'0.00%'},lambda r:r[0]=='Adaptive DAG')
    notes=[
      ['01','실험 범위','기존의 고정 시나리오와 부모 변수 목록을 사용했다. 일부 카드는 과거 LLM이 제안했다. 이번 생성에서는 API를 호출하지 않았다.'],
      ['02','조건부 분포','변수별로 학습 표본 일부를 가려 후보 가중치의 로그 손실을 비교했다. 조건부 확률표를 이용해 순서대로 표본을 뽑았다.'],
      ['03','Type 1','관측 카드와 학습 전체의 분포를 섞었다. 후보 행에 가중치를 주어 이산화한 주변분포와 선택한 결합분포를 보정했다.'],
      ['04','Type 2','전체 조건이 동시에 나타난 학습 행은 0개다. 세 쌍의 참조 집단을 활용해 나머지 열을 생성했다.'],
      ['05','Type 3','Adult 연령 59~66세, Shoppers 관리 페이지 수 8~15회, Credit 두 축의 범위 확장이다. 경기침체 충격은 적용하지 않았다.'],
      ['06','Credit 세부 조건','나이 50~57세와 한도 81만~100만 또는 한도 81만~100만과 최근 청구액 62.7만~72.6만을 조합했다. 두 카드에 기존 납부·청구 비율 제한을 적용했다.'],
      ['07','타깃','실제 학습표에서 적합한 로지스틱 회귀 확률로 각 행의 타깃을 추출했다. 양성은 Adult 연소득 5만 달러 초과, Credit 다음 달 채무불이행, Shoppers 구매다.'],
      ['08','Pair TVD','학습표에서 정한 구간으로 이산화한 뒤 모든 열 쌍에서 합성표와 실제 평가표의 결합분포 총변동거리를 평균했다. 타깃도 포함한다.'],
      ['09','C2ST','실제 평가표와 같은 수의 합성 행을 뽑아 ExtraTrees로 구분했다. 3겹 교차검증 판별 AUC가 0.5에 가까울수록 구분이 어려웠다.'],
      ['10','TSTR','합성 1만 행으로 로지스틱 회귀를 학습하고 실제 평가표에서 AUC와 F1을 측정했다. F1 임계값은 0.5다. 타깃 생성에도 로지스틱 회귀를 사용했다.'],
      ['11','비교 출처','기존 1221 Type 1 결과와 1222 Credit 1만 행 결과를 사용했다. 기존 모델은 재학습하지 않았다. 새 생성 시드는 1214이며 반복 실험은 수행하지 않았다.'],
      ['12','UMAP','데이터셋마다 실제 학습표와 세 합성표를 한 번에 투영했다. 모든 열을 사용하고 거리 Manhattan, 이웃 30, min_dist 0.12, 시드 1215로 맞췄다.'],
      ['13','해석 한계','조건 충족과 UMAP만으로 미관측 조합의 실제 복원 성능을 알 수 없다. 학습 행과 일치하는 합성 행을 포함하므로 비공개 연구용으로 사용한다.']]
    sheet('실험 조건','연구 설계와 해석 범위','Adaptive DAG는 이번 실험의 표시명이다. 모델 순위는 이 실험에서 비교한 방법에 한정한다.',
          ['순서','항목','설명'],[10,25,100],notes)
    file=out/'SJDS_DAG_Type1.xlsx'
    wb.save(file)
    book=load_workbook(file)
    assert book['Type 1'].max_row==27 and book['카드별 검증'].max_row==79
    print(book.sheetnames)
if __name__=='__main__':workbook()
