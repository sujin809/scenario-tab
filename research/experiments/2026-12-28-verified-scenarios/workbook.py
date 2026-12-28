"""Korean labels and units for the published aggregate tables."""
from openpyxl import Workbook,load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, PatternFill, Alignment
from summarize import read,R,pd

book=Workbook()
book.remove(book.active)
def sheet(name,data,cols,labels,caption,percent=()):
    ws=book.create_sheet(title=name)
    ws.sheet_view.showGridLines=False
    ws.freeze_panes='B4'
    ws.sheet_properties.pageSetUpPr.fitToPage=True
    ws.page_setup.orientation='landscape'
    ws.page_setup.fitToWidth=1
    ws.page_setup.fitToHeight=0
    ws.sheet_properties.tabColor='167E87'
    helper={'condition':49,'task':43,'group':42,'situation':58,'relation':50,'extra':35,'reason':62,'caution':54}
    keys=cols.split()
    for i,c in enumerate(keys,1):
        ws.column_dimensions[get_column_letter(i)].width=helper.get(c,17)
    for row,txt in [(1,name),(2,caption)]:
        ws.merge_cells(start_row=row,end_row=row,start_column=1,end_column=len(keys))
        cell=ws.cell(row,1,txt)
        cell.font=Font(name='맑은 고딕',bold=True,size=15 if row==1 else 10,color='FFFFFF' if row==1 else '182E49')
        cell.fill=PatternFill('solid',fgColor='1A3451' if row==1 else 'DCEEED')
        cell.alignment=Alignment(wrap_text=True,vertical='center',indent=1)
        ws.row_dimensions[row].height=33 if row==1 else 42
    assert len(labels.split('|'))==len(keys)
    ws.append(labels.split('|'))
    for r in data[keys].itertuples(index=False,name=None):
        ws.append([None if pd.isna(v) else v for v in r])
    for i in range(3,ws.max_row+1):
        ws.row_dimensions[i].height=46 if i==3 else (66 if 'reason' in keys else 42 if 'condition' in keys or 'task' in keys else 25)
        for j,k in enumerate(keys,1):
            c=ws.cell(i,j)
            c.font=Font(name='맑은 고딕',size=10,bold=i==3 or j==1,color='FFFFFF' if i==3 else '1A3451')
            c.alignment=Alignment(vertical='center',horizontal='left' if k in helper else 'center',wrap_text=True)
            color='137C81' if i==3 else ('F0F6FA' if i%2==0 else 'FFFFFF')
            if c.value in ['통과','보류','제외']:color='D3F3ED' if c.value=='통과' else 'FFF2D6'
            c.fill=PatternFill('solid',fgColor=color)
            if k in percent:c.number_format='0.0%'
            elif isinstance(c.value,float):c.number_format='0.0000'
    ws.auto_filter.ref=f'A3:{get_column_letter(len(keys))}{ws.max_row}'

sheet('1 기존 분포 재현',read('benchmark').replace({'archived':'기존 기록','rerun':'재실행'}),
    'dataset method source n eval_n pair c2st auc f1 copy',
    '데이터|방법|출처|합성 행|평가 실측|Pair TVD ↓|C2ST ↘ 0.5|AUC ↑|F1 ↑|학습 행 일치',
    'Ours는 Adaptive DAG다. 기존 벤치마크에서 생성한 결과이며 군집 가리기와 별도다.',['copy'])
sheet('2-A 지정한 조합',read('a_summary'),
    'dataset cases held low_control_rate low_generated_rate low_missed low_control low_generated passed passed_low_missed passed_low_generated',
    '데이터|과제 수|가린 건수|Type 1 저밀도 비율|2-A 저밀도 비율|저밀도 미도달|추가 Type 1 도달|2-A 도달|검증 통과 과제|통과분 미도달|통과분 2-A 도달',
    '각 과제에서 Type 1 1만 행이 놓친 저밀도 실측에 9천 행을 추가한다. 과제 간 같은 실측이 반복해서 집계될 수 있다.',
    ['low_control_rate','low_generated_rate'])
sheet('2-B 가설에서 찾은 조합',read('b_summary'),
    'dataset cases present repeat type1_90k missed added_control added_generated missed_110k added_110k repeat_110k passed passed_repeat_110k',
    '데이터|명세 수|실제 존재 명세|3회 도달 명세|Type 1 9만 행에 있는 명세|1만 행 미도달 건|추가 Type 1 도달|2-B 도달|11만 행 미도달 건|2-B 1회 이상|2-B 3회 모두|검증 통과 명세|통과분 3회 모두',
    '명세 수와 실측 건수를 구분한다. 11만 행 비교는 Type 1을 더 뽑아도 효과가 남는지 확인한다.')
sheet('3 집단별 예측',read('utility_summary'),
    'branch dataset tasks usable real resample basic scenario gain wins ties losses ci_above',
    '유형|데이터|전체|비교 가능|실측만|실측 재추출|Type 1 추가|Type 2 추가|Type 1 대비|개선|동률|하락|95% 구간 양수',
    '상위 100건에서 실제 대상을 찾은 수의 평균이다. 세 번 모두 추가 가능하고 두 결과가 모두 있는 과제만 집계했다.')
v=read('verification')
sheet('생성 후 검증',v,'branch dataset situation condition relation extra decision reason caution',
    '유형|데이터|제안한 상황|명세|주요 관계|추가 행동|판정|이유|해석 한계',
    '가린 데이터는 판정에 쓰지 않았다. 통과는 방향의 일관성만 뜻한다.')
sheet('실측으로 확인한 방향',read('held_checks'),
    'branch dataset condition decision held actual_relation actual_extra evaluable',
    '유형|데이터|명세|생성 후 판정|실제 건수|관계 변화|추가 행동 변화|둘 다 측정 가능',
    '양수면 예상 방향이다. 빈칸은 비교할 근거가 없다는 뜻이다. 적은 사례의 방향은 참고용이다.')
sheet('집단별 예측 상세',read('tasks').rename(columns={'실측 재추출':'resample','Type 1':'basic','Type 2':'scenario'}).query("scope=='집단별'"),
    'branch dataset group task condition usable 실측만 resample basic scenario gain type1_lo type1_hi',
    '유형|데이터|가린 집단|예측할 대상|생성 조건|비교 가능|실측만|재추출|Type 1|Type 2|차이|하한|상한',
    'Type 2와 Type 1의 상위 100건 적중 수 차이와 짝지은 부트스트랩 95% 구간이다.')
book.save(R.parent/'Results.xlsx')
assert len(load_workbook(R.parent/'Results.xlsx',read_only=True).sheetnames)==7
