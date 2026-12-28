"""Extend the original results workbook with observed scenarios and common targets."""
from pathlib import Path
import sys

TOP=Path(__file__).resolve().parent
sys.path.insert(0,str(TOP.parent/'2026-12-28-expansion'))
import summarize
summarize.R=TOP/'results'
from workbook import sheet,book,read

book.worksheets[0]['A2']='Ours는 학습표에서 LLM이 제안한 관측 시나리오를 확인한 뒤 Adaptive DAG로 생성했다. 나머지 세 방법은 같은 평가표의 저장 결과다.'
sheet('관측 시나리오 선택',read('scenario_profiles').replace({'corrected':{True:'문장으로 교정',False:'번호 일치'}}),
      'dataset task group condition scenario event_a event_b corrected train train_both generated generated_both share_tvd other_abs_gap',
      '데이터|평가 설정|가린 군집|추가로 가린 조건|선택한 상황 원문|첫 번째 사건|두 번째 사건|변수 번호|학습 행|둘 다 관측|합성 행|둘 다 생성|배정 비중 TVD|기타 사건 오차',
      '추가 제거 후 남은 학습표만 사용했다. 각 사건의 해당 여부로 네 집단을 구성했다. 오차는 선택한 두 열을 제외한 사건의 집단별 비율 차이 절댓값을 학습 비중으로 평균했다.')
sheet('네 집단과 생성량',read('scenario_groups'),
      'dataset task group condition situation observed generated training_share generated_share other_abs_gap',
      '데이터|평가 설정|가린 군집|추가로 가린 조건|관측 시나리오|학습 행|합성 행|학습 비중|생성 비중|기타 사건 오차',
      '실험 1은 1만 행, 군집 실험은 일반 Type 1의 세 번 합계 9천 행이다. 후보에서 무작위 추출했으므로 생성 비중에는 표본 변동이 있다.',['training_share','generated_share','other_abs_gap'])
sheet('가린 군집 전체',read('folds'),
      'dataset group train hidden per_type type1 type2 both type2_only type1_only neither matched matched_reached',
      '데이터|가린 군집|학습 행|가린 행|유형별 행|Type 1|Type 2|공통|Type 2만|Type 1만|둘 다 미도달|조건 해당|해당 명세로 도달',
      '각각 9천 행으로 전체 가린 실측에 도달했는지 비교한다. 마지막 두 열은 제안 조건을 만족하는 실측에 한정한다.')
sheet('이전 저밀도 대상 고정',read('fixed_comparison'),
      'dataset task group low_missed previous current scenario',
      '데이터|평가 설정|가린 군집|이전 저밀도 미도달|이전 Type 1|새 Type 1|Type 2',
      '이전 기준 표본이 놓친 저밀도 실측을 그대로 두고 동일한 9천 행 예산에서 비교했다. 지정 복원은 과제 간 중복 가능.')
sheet('같은 실측에 도달',read('on_same_targets'),
      'dataset group target previous current matched_reached',
      '데이터|가린 군집|조건 해당|이전 Type 1|새 Type 1|해당 Type 2',
      '전체 15개 분할의 조건 실측을 기준으로 각 9천 행을 비교했다. 같은 실측이 여러 조건에 해당해도 한 번만 센다.')
sheet('조건과 부분 조합',read('margins'),
      'dataset group condition subset train hidden old_9000 new_9000 old_90000 new_90000',
      '데이터|가린 군집|제안한 세 조건|확인할 조건|학습|가린 실측|이전 9천|신규 9천|이전 9만|신규 9만',
      '자체 제안에 대해 세 조건 모두 또는 두 조건을 충족하는 행 수다. 여러 행에 중복 집계될 수 있다. 거리에 따른 도달과 구분한다.')
for k in ['관측 시나리오 선택','조건과 부분 조합']:
    book[k].column_dimensions['E' if k=='관측 시나리오 선택' else 'D'].width=47
book['이전 저밀도 대상 고정'].column_dimensions['D'].width=24
book['명세별 검증 근거']['A2']='양수이면 해당 가설과 방향이 같다. 계산할 수 없을 때는 빈칸이다. 가설과 판정은 기존 Type 2를 그대로 사용했다.'
book.save(TOP/'Results.xlsx')
