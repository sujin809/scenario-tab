"""Write a Korean workbook from public aggregate CSVs."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from openpyxl import Workbook,load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.styles import Alignment,Font,PatternFill
from cases import PEOPLE,ARMS,FIND,SCOPE

def display(folder,out):
    book=Workbook()
    book.remove(book.active)
    def read(csv):
        return pd.read_csv(folder/(csv+'.csv'))
    def tab(name,title,note,df,cols,mark):
        w=book.create_sheet(name)
        w.freeze_panes='B5'
        w.sheet_view.showGridLines=False
        w.sheet_view.zoomScale=78
        w.sheet_properties.pageSetUpPr.fitToPage=True
        w.page_setup.orientation='landscape';w.page_setup.paperSize=w.PAPERSIZE_A3
        w.page_setup.fitToWidth=1;w.page_setup.fitToHeight=0
        w.print_title_rows='1:4'
        w.sheet_properties.tabColor='007B77'
        def put(i,j,value,bg,fg,bold=False,size=11):
            cell=w.cell(i,j,value)
            cell.font=Font(name='Malgun Gothic',color=fg,size=size,bold=bold)
            cell.fill=PatternFill('solid',fgColor=bg)
            cell.alignment=Alignment(wrap_text=True,vertical='center',horizontal='left' if isinstance(value,str) else 'right',indent=1)
            return cell
        for i,v in [(1,title),(2,note)]:
            w.merge_cells(start_row=i,end_row=i,start_column=1,end_column=len(cols))
            put(i,1,v,'103856' if i==1 else 'E9F1F8','FFFFFF' if i==1 else '31485A',i==1,16 if i==1 else 11)
            w.row_dimensions[i].height=40 if i==1 else 56
        w.row_dimensions[3].height=5
        w.row_dimensions[4].height=42
        for j,(field,head,width,fmt) in enumerate(cols,1):
            put(4,j,head,'205980','FFFFFF',True)
            w.column_dimensions[get_column_letter(j)].width=width
        for i,(_,row) in enumerate(df.iterrows(),5):
            yes=mark(row);w.row_dimensions[i].height=52
            for j,(field,head,width,fmt) in enumerate(cols,1):
                val=row[field]
                if isinstance(val,np.generic):val=val.item()
                if pd.isna(val):val='평가 안 함'
                a=put(i,j,val,'D6F4ED' if yes else 'F1F5F9' if i%2 else 'FFFFFF','05675F' if yes else '163445',yes,10)
                if fmt:a.number_format=fmt
        w.auto_filter.ref=f'A4:{get_column_letter(len(cols))}{4+len(df)}'
    for_group=('cohort','학습에서 뺀 고객의 대표 특징',39,None)
    arm=('action','학습표에 무엇을 추가했나',42,None)
    part=('who','누구에게 시험했나',33,None)
    method=('policy','고객을 어떻게 골랐나',38,None)
    def num(k,t,f='#,##0',width=15):return (k,t,width,f)
    base=[num('n','평가 고객'),num('positives','실제 연체자'),num('k10','검토 인원'),num('hits10','찾은 연체자'),
          num('precision10','선택한 사람 중 연체자','0.00%',18),num('recall10','전체 연체자 중 발견한 비율','0.00%',19)]
    total=read('risk')
    total['cohort']=total.group.map(PEOPLE);total['action']=total.arm.map(ARMS);total['who']=total.scope.map(SCOPE)
    ci=read('risk_uncertainty')
    joined=total[total.arm=='context'].merge(ci[ci.reference=='real'],on=['group','scope','n'])
    comp=total[total.arm=='real'][['group','scope','hits10']].rename(columns={'hits10':'before'})
    joined=joined.merge(comp,on=['group','scope'])
    tab('연체 예측 요약','한 집단을 통째로 숨기고 같은 수의 실제 고객을 골랐을 때 다음 달 연체자를 몇 명 찾았나',
        '숨긴 집단 안에서 위험 점수 상위 10%를 골랐다. 추가 전에는 실제 고객만 학습했다. 추가 후에는 군집 특성의 구간을 조합해 생성한 고객을 더했다. 차이의 하한과 상한은 같은 평가 고객을 2,000회 다시 뽑은 95% 구간이다. 초록색은 본문 예시다.',
        joined[joined.scope=='all'].sort_values('group',ascending=False),[for_group,num('added','합성 고객 추가 수')]+base[:3]+
        [num('before','추가 전 발견'),num('hits10','추가 후 발견'),num('delta_hits','발견 인원 차이'),num('lo','차이 하한'),num('hi','차이 상한')],lambda r:r.group==5)
    tab('일곱 가지 학습 방법','학습 방법만 바꿨을 때 같은 평가 고객 중 실제 연체자를 몇 명 찾았나',
        '위에서부터 전체 집단, 세 시나리오 중 하나 이상에 맞는 고객, 세 시나리오 모두와 다른 고객, 첫 번째 시나리오에 맞는 고객을 각각 살펴볼 수 있다. 각 범위에서 상위 10%를 새로 골랐다. 범위가 겹치므로 발견 수를 더하지 않는다. 초록색은 구간을 조합해 합성한 경우다.',
        total,[for_group,part,arm,num('added','추가 수')]+base+[num('auc','전체 위험 순위 구별력 AUC','0.0000'),num('ap','평균 정밀도','0.0000'),num('brier','예측 확률 오차 Brier','0.0000')],lambda r:r.arm=='context')
    tab('검토 인원을 바꾼 경우','검토할 수 있는 인원을 5%, 10%, 20%로 바꾸면 결과가 달라지는가',
        '같은 집단에서 검토할 인원만 바꾼 결과다. 기준 실험은 10%이며 소수점 이하는 버린다. 초록색은 구간을 조합해 합성한 경우다.',
        total.loc[total.scope=='all'],[for_group,arm]+base[:2]+[num(k+str(pc),str(pc)+'% '+t) for pc in (5,10,20) for k,t in [('k','검토'),('hits','발견')]],lambda r:r.arm=='context')
    details=read('discovery_summary')
    details['cohort']=details.group.map(PEOPLE);details['policy']=details.method.map(FIND)
    for key,name,title in [('all','고객군 찾기','실제 고객 6,000명 중 600명을 고르면 숨겨 둔 집단 고객이 몇 명 포함되는가'),('outside','조건 밖 고객 찾기','시나리오에 정확히 일치하는 고객을 제외한 뒤 남은 사람 중 10%를 고른 경우')]:
        df=details[details.scope==key]
        tab(name,title,'평가 묶음 다섯 개를 합산했다. 각 묶음에서 별도로 고객을 골랐다. 동점자는 무작위로 뽑는 경우의 평균을 쓰므로 인원에 소수점이 생길 수 있다. 초록색은 합성 고객으로 학습한 경우다.',
            df,[for_group,method,num('n','평가 인원'),num('positives','실제 해당 고객'),num('budget','총 선택 인원'),num('hits','맞힌 인원','#,##0.0'),num('precision','선택 중 해당 비율','0.00%'),num('recall','해당 고객 중 찾은 비율','0.00%'),num('ap','평균 정밀도','0.0000')],lambda r:r.method=='synth')
    q=read('risk_scopes')
    q['cohort']=q.group.map(PEOPLE);q['who']=q.scope.map(SCOPE)
    q['why']=np.where(q.eligible,'비교함','평가 인원 또는 연체·비연체 인원 부족')
    tab('표본 확인','연체 예측을 비교할 수 있는 사례인가','평가 고객이 100명 이상이고 연체자와 비연체자가 각각 20명 이상일 때만 비교했다. 표의 초록색은 이 기준을 통과하지 못한 경우다.',
        q,[for_group,part]+base[:2]+[('why','평가 여부',42,None)],lambda r:not r.eligible)
    book.save(out)
    assert len(load_workbook(out).sheetnames)==6

if __name__=='__main__':
    display(Path(sys.argv[1]),Path(sys.argv[2]))
