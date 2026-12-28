"""Korean labels and units for the published aggregate tables."""
from openpyxl import Workbook,load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, PatternFill, Alignment
from summarize import read,R,pd,ARMS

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
    helper={'condition':49,'task':18,'prediction':42,'review':56,'group':42,'situation':58,'relation':50,'extra':35,'reason':62,'caution':54}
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
        ws.row_dimensions[i].height=46 if i==3 else (91 if 'reason' in keys else 78 if "condition" in keys or 'task' in keys else 25)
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
    'Ours는 Adaptive DAG다. 기존 벤치마크의 결과로 군집 가리기와 별도다.',['copy'])
s=read('summary')
sheet('2 저밀도 실측 추가 도달',s,
    'task dataset jobs ordinary_low tail_low plain_low scenario_low low_missed ordinary_rare tail_rare strict_rare plain_rare scenario_rare unique_rare',
    '평가 설정|데이터|과제 수|일반 Type 1 비율|저밀도 우선 Type 1 비율|밀도 선택 전 비율|Type 2 비율|저밀도 미도달|일반 Type 1|저밀도 우선 Type 1|저밀도 한정 재추출|밀도 선택 전|Type 2|두 Type 1 모두 놓친 Type 2 도달',
    '비율은 저밀도에 놓인 합성 행의 비중이다. 뒤의 수는 초기 1만 행이 놓친 저밀도 실측 중 추가 9천 행으로 도달한 건수다. 지정 복원 과제 사이에서 실측이 중복될 수 있다.',
    ['ordinary_low','tail_low','plain_low','scenario_low'])
sheet('2 전체 추가 도달',s,
    'task dataset held missed ordinary_added tail_added strict_added plain_added scenario_added unique_added missed_110k scenario_added_110k scenario_repeat_110k supported_repeat_110k',
    '평가 설정|데이터|조건 실측|1만 미도달|일반 Type 1|저밀도 우선 Type 1|저밀도 한정 재추출|밀도 선택 전|Type 2|두 대조 모두 놓친 Type 2 도달|11만 미도달|11만 이후 Type 2|11만 이후 3회 모두|해당 건 중 검증 통과',
    '밀도와 무관하게 센 건수다. 11만 행 비교는 자체 제안에만 적용한다. 명세가 겹치는 실측은 자체 제안 분할 안에서 한 번만 센다.')
sheet('2 가설 검증',s,
    'task dataset specs present both_type1 reviewed train_ok synth_both verified verified_present actual_tested actual_both verified_actual',
    '평가 설정|데이터|명세 수|실측 존재|실측과 Type 1 모두 존재|설명 연결|학습 방향 일치|생성 방향 모두 일치|검증 통과|통과 및 실측 존재|실측 행동 비교 가능|실측 두 방향 일치|통과 및 실측 방향 일치',
    '조건의 실재와 가설의 검증은 서로 다른 질문이다. 제안한 상황의 동기나 원인을 입증하지 않는다. Type 1 확인 표본은 지정 복원 3만, 자체 제안 9만이다.')
x=read('outer_summary')
sheet('3 집단별 예측',x,
    'task dataset jobs usable real resample ordinary tail plain scenario gain wins ties losses unique_win ci_above',
    '평가 설정|데이터|과제 수|비교 가능|실측만|실측 재추출|일반 Type 1|저밀도 우선 Type 1|밀도 선택 전|Type 2|일반 Type 1 대비|개선|동률|하락|단독 최고|95% 구간 양수',
    '상위 100건 중 적중 수의 평균이다. 추가 가능한 행이 매번 있고 정답 두 종류가 있는 과제만 집계한다. 구간은 개별 과제별 일반 Type 1 대비 차이다.')
v=read('verification')
sheet('명세별 검증 근거',v,
    'task dataset situation condition relation extra review min_pair train_direction main_matches extra_matches verdict reason held once repeat repeat_110k actual_main actual_extra',
    '평가 설정|데이터|가설|최종 조건|주요 관계|추가 행동|설명과 한계|최소 쌍 표본|학습 근거|관계 일치 횟수|추가 행동 일치 횟수|판정|판정 근거|해당 실측|한 번 이상 도달|3회 도달|11만 이후 3회|실측 관계|실측 추가 행동',
    '실측 두 행동은 양수일 때 가설과 같은 방향이다. 계산할 수 없으면 빈칸이다. 최종 설명은 저장된 제안에 대한 이번 검토다.')
sheet('지정 복원 미지정 변수',v.query('task=="지정 복원"'),
    'dataset condition held free_repeat precision distinct matched_size scenario_tvd matched_tvd',
    '데이터|제거한 조건|가린 실측|3회 도달|정밀도|고유 행 비율|비교 크기|Type 2 TVD|동일 조건 Type 1 TVD',
    '세 열을 뺀 변수만 비교한다. 같은 조건의 Type 1이 20건보다 적으면 TVD를 계산하지 않았다.',['precision','distinct'])
sheet('자체 제안 동일 조건 비교',v.query('task=="자체 제안"'),
    'dataset condition held once repeat precision distinct matches matched_repeat',
    '데이터|제안 조건|실측|1회 이상|3회 모두|정밀도|고유 행 비율|9만 중 조건 일치|조건 일치 재추출 3회',
    '동일 조건 재추출은 Type 1 9만 행에서 조건 일치분을 찾아 같은 크기로 복원 추출한 결과다.',['precision','distinct'])
sheet('과제별 추가 도달',read('regions'),
    'task dataset group condition held missed low_missed ordinary_rare tail_rare plain_rare scenario_rare scenario_added',
    '평가 설정|데이터|가린 군집|시나리오 조건|실측|미도달|저밀도 미도달|일반 Type 1|저밀도 우선 Type 1|밀도 선택 전|Type 2|Type 2 전체 추가',
    '초기 1만 행이 놓친 저밀도 사례에 추가로 도달한 수를 비교한다. 마지막 열은 모든 밀도의 추가 도달이다.')
for file,caption in [('outer','군집별 적중 수'),('inner','지정 조합 안의 예측')]:
    sheet(caption,read(file).replace({'comparable':{True:'포함',False:'제외'}}),
        'dataset task group condition prediction arm eligible positive comparable add_min add_max top hits auc ap'+(' type1_lo type1_hi' if file=='outer' else ''),
        '데이터|평가 설정|가린 군집|조건|예측 대상|학습 구성|대상 수|양성|집계|최소 추가|최대 추가|선정 수|적중 수|AUC|평균 정밀도'+('|Type 1 대비 하한|Type 1 대비 상한' if file=='outer' else ''),
        '가린 군집에서 상위 100건을 선정했다. 구간은 일반 Type 1과의 차이다.' if file=='outer' else '제거한 조합 안에서 상위 10%를 선정했다. 양성이 없거나 음성이 없으면 비교에서 제외한다.')
d=read('density').replace({'arm':{v:k for k,v in ARMS.items()}})
sheet('투영 전 분리',d,'task dataset arm mixing low20 low10 low05',
    '평가 설정|데이터|생성 방식|이웃 혼합도|상위 20%|상위 10%|상위 5%',
    '출처가 다른 이웃이 차지하는 비율과 거리 문턱별 저밀도 합성 행 비율이다. 분리 자체로 새로운 관계를 입증할 수 없다.',['mixing','low20','low10','low05'])
sheet('지도별 저밀도 비율',read('map_metrics').replace({'view':{'fixed':'Type 1 고정','train':'학습표 공동','all':'공통 변수 공동','cluster':'군집 변수 공동'}}),
    'dataset view real type1 type2 low_map','데이터|지도|실측|Type 1|Type 2|저밀도 비율',
    '대표 분할의 투영 결과다. 실측 도달은 투영 전 변수에서 측정했다.',['low_map'])
sheet('1 군집 전이 진단',read('benchmark_folds').merge(read('regions').query('mask_rank==0')[['dataset','fold','group']],on=['dataset','fold']),
    'dataset group n held balanced_n pair c2st auc f1',
    '데이터|가린 집단|합성 행|실측|비교 표본|Pair TVD|C2ST|AUC|F1',
    '네 군집으로 학습한 Type 1과 나머지 한 군집의 차이를 확인한다. 전체 벤치마크와 구분한다.')
book.save(R.parent/'Results.xlsx')
