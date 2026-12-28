# SJDS

**[현재 설정과 실험 1·2·3](research/experiments/2026-12-28-expansion/)** · [결과 엑셀](research/experiments/2026-12-28-expansion/Results.xlsx) · [세 데이터셋 공유 UMAP](research/experiments/2026-12-28-expansion/Shared_UMAP.pdf) · [전체 원본을 회색으로 표시한 네 칸 그림](research/experiments/2026-12-28-expansion/All_real_UMAP.pdf) · [생성 후 검증](research/experiments/2026-12-28-expansion/results/verification.csv)

[이전 실험의 시나리오별 DAG](research/experiments/2026-12-28-edges/) · [지정한 조합을 가리는 예비 실험](research/experiments/2026-12-28-masked-type2a/)

[Type 1이 놓친 실제 사례를 Type 2가 얼마나 더 복원했나](research/experiments/2026-12-28-coverage-views/) · [세 데이터셋 공유 UMAP](research/experiments/2026-12-28-coverage-views/Shared_UMAP.pdf) · [15개 집단 비교](research/experiments/2026-12-28-coverage-views/figures/groups.png)

**[유형 분리 직후의 설정과 결과](research/experiments/2026-12-28-types/)** · [실험 1](research/experiments/2026-12-28-types/results/benchmark.csv) · [실험 2](research/experiments/2026-12-28-types/results/summary.csv) · [실험 3](research/experiments/2026-12-28-types/results/tasks.csv) · [공동 UMAP](research/experiments/2026-12-28-types/Joint_UMAP_by_dataset.pdf)

[행동 가설 명세 개선 후 세 실험](research/experiments/2026-12-28-aligned/) · [미관측 명세별 결과](research/experiments/2026-12-28-aligned/results/overview.csv)

[이전 미팅 설정과 실험 1~3 요약 · 유형 분리 전](research/MEETING-2026-12-28.md) · [발표용 UMAP](research/experiments/2026-12-28-common/Joint_UMAP_by_dataset.pdf) · [전체 결과표](research/experiments/2026-12-28-common/REPORT.md)

**관측된 변수 간 관계를 바탕으로 새로운 집단을 제안하고 정형 데이터를 합성하는 방법**

---

**SJDS**(Scenario-Guided Joint Distribution Synthesis)는 관측된 표에서 변수 간 관계를 분석하고, 그 관계를 바탕으로 표에 나타나지 않은 집단을 제안하고 생성하는 방법을 연구합니다. 대규모 언어 모델(LLM)이 집단에 대한 가설을 세우고, 통계 생성기인 Adaptive DAG로 그 집단의 공통된 행동과 구성원 사이의 차이를 담은 행들을 만드는 것이 목표입니다.

> **연구 질문**　기존 테이블에서 관측된 변수 간 관계를 바탕으로, 관측되지 않았던 새로운 상황을 제안하고 그에 해당하는 데이터를 생성할 수 있을까?

---

## 개요

실제 표에는 특정 시점과 환경에서 수집한 사례만 담깁니다. 예를 들어 신용카드 기록에서 한도를 많이 쓰는 고객과 매달 일부를 갚는 고객을 각각 관찰했다고 가정해 봅시다. **한도의 상당 부분을 여러 달 사용하면서도 매달 일부를 갚아 연체로 넘어가지 않는 고객층**도 존재할 수 있을까요?

우리는 이런 집단의 존재 가능성과 구성원이 공유하는 변수 간 관계에 대한 가설을 **시나리오**라고 정의합니다. 하나의 시나리오가 하나의 부분 분포를 설명합니다. 위 가설을 따르는 고객들은 높은 한도 사용률이 지속된다는 공통점이 있으면서도 한도, 청구액, 납부 비율, 지속 기간은 서로 다를 수 있습니다.

SJDS의 생성 과정은 다섯 단계로 설계했습니다.

1. **데이터 프로파일링** — 변수의 의미와 단위, 분포, 의존 관계, 논리적 제약을 파악합니다. 예를 들어 사용률이 높은 달에 일부를 납부한 고객 중 다음 달에도 사용률이 높았던 비율을 계산합니다.
2. **시나리오 제안** — LLM이 관측된 통계와 변수의 의미를 바탕으로 사회적·현실적 의미가 있는 상황을 직접 제안합니다. 어떤 집단을 놓치고 있을 수 있는지, 그 집단이 빠지면 어떤 판단이 어려워지는지, 가설이 맞으면 어떤 행동이 함께 나타날지를 설명합니다. 직접 관측한 관계와 새로 추론한 부분을 구분해 기록합니다.
3. **시나리오 명세** — 가설을 생성기가 조정할 확률과 보존할 관계로 옮깁니다. 위 사례에서는 사용률이 높은 상태가 이어질 확률을 높이고 한도·청구액·납부액의 일관성을 유지합니다. 예측 대상인 미래 연체 여부는 고정하지 않습니다.
4. **Adaptive DAG를 이용한 생성** — 변수 간 의존 관계를 방향성 비순환 그래프(DAG)로 표현합니다. 각 변수의 값을 앞서 생성한 변수에 따라 순서대로 뽑고, 명세가 지정한 조건부 분포를 조정해 다양한 행을 만듭니다.
5. **생성 후 검증** — 학습 행 복제, 조건과 규칙 위반을 검사합니다. 학습표에 근거가 있고 생성한 세 표에서 제안한 관계와 추가 행동이 모두 예상 방향으로 관찰되는지 확인해 통과·보류·제외를 기록합니다.

**시나리오에 맞춘 연결**　[새 생성 방식](research/experiments/2026-12-28-edges/protocol.md)은 시나리오가 제안한 관계를 학습표에서 점검합니다. 근거가 있을 때만 해당 노드에서 기존 부모의 영향을 조정하거나 먼저 생성한 변수를 직접 연결합니다. 나머지 관계는 유지합니다.

**가설 제안 단계**　[세 표 실험](research/experiments/2026-12-27-verified/)에서 LLM은 사회적 상황과 관측 단서, 예상 행동을 제안했습니다. 학습 통계로 세부 맥락을 찾고 별도 검토 후 실행 조건과 행동 관계를 고정했습니다. Adaptive DAG가 그 조건에 맞는 행을 만듭니다. [시나리오 유형의 수식적 정의](research/SCENARIO_TYPES.md) · [방법](research/METHOD.md) · [명세 양식](research/SCENARIO_TEMPLATE.md)

## 시나리오 유형

| 유형 | 생성하려는 집단 | 생성 방법 | 검증 기준 |
|---|---|---|---|
| **Type 1 · 기존 집단 재현** | 학습표에 관측된 집단 | Adaptive DAG로 학습한 분포에서 추출 | 변수 간 관계와 예측 성능을 얼마나 보존하는가? |
| **Type 2 · 시나리오 기반 분포 확장** | 관측한 관계에 근거해 제안한 미관측 집단 | 조건부 Adaptive DAG로 생성하고 주요 관계의 빈도를 보존하면서 Type 1에서 드문 후보를 우선 선택 | 저밀도 실측에 추가로 도달하고, 가설이 예측한 행동도 나타나는가? |

이번 실험에서는 기존 2-A와 2-B를 **같은 Type 2를 검증하는 두 실험**으로 다룹니다. 실제 조합을 알려 주고 모두 가리는 경우에는 생성 능력을, 네 군집만 보고 상황과 조건을 제안하게 하는 경우에는 발견 가능성까지 평가합니다. 두 경우 모두 생성기가 받은 표에서 세 조건의 동시 관측은 0건입니다. 저밀도 도달과 새로운 행동의 근거는 따로 측정합니다.

기존 표에서 드문 조건을 만족하는 행을 더 많이 뽑기만 해도 변수 간 관계가 달라 보일 수 있습니다. [Credit·Adult·Shoppers 사례](research/experiments/2026-12-27-reweighting/)와 [이 효과를 구분하기 위해 검토 중인 기준](research/SCENARIO_EVIDENCE.md)을 함께 기록했습니다.

### 실험 설계

1. **기존 분포 재현** — Adult, Credit, Shoppers에서 기존 합성 방법과 비교합니다. 변수 쌍의 분포 차이(Pairwise TVD), 실측과 합성 행의 판별 성능(C2ST), 합성표로 학습해 실측표에서 평가한 AUC와 F1을 측정하고 UMAP으로 분포를 확인합니다.
2. **지정한 조합 복원과 미관측 집단 제안** — 평가자가 실제 표에서 한 군집을 통째로 가립니다. 자체 제안 실험에서는 남은 네 군집만 보고 제안합니다. 지정 복원 실험에서는 이 네 군집에서 지정한 조합을 추가로 가리고 복원합니다. 시나리오의 조건을 충족하는 가린 실측이 있는지, 그중 같은 조건을 만족하는 가까운 합성 이웃이 생긴 사례가 있는지 먼저 확인합니다. 초기 Type 1이 놓친 실측을 얼마나 더 복원하는지 봅니다. 기존 집단과 구별되는 공통점, 지정하지 않은 변수의 분포와 관계, 집단 내 다양성도 검증합니다.
3. **집단별 예측 효용** — 각 집단에서 두드러진 행동을 예측 과제로 정합니다. 예를 들어 연체가 반복된 집단에서는 이번 달 잔액을 이월한 고객 중 다음 달에 연체한 고객을 예측합니다. 실측만 사용한 경우와 실측 재추출, 일반 및 저밀도 우선 Type 1, 밀도 선택 전 시나리오와 최종 Type 2를 각각 같은 수만큼 추가한 경우를 비교합니다.

**군집화는 평가 단계에서만 사용합니다.** [공통 분할 실험](research/experiments/2026-12-28-common/)에서는 세 데이터셋에 같은 특성 선정 기준을 적용해 실측을 다섯 집단으로 나눴습니다. 한 집단을 통째로 가리고 나머지 네 집단의 학습 집계와 변수 설명으로 시나리오를 제안했습니다. 가린 집단의 통계, 군집 배정과 정답은 제안에 제공하지 않았습니다.

[부분집단에 대한 평가 설계와 사후 점검](research/experiments/2026-12-28-partial/)에서는 개별 값과 두 조건씩의 증거가 학습표에 남아 있는지 확인했습니다. Shoppers에서 3월에 처음 방문해 상품 페이지를 한 개 본 기록은 학습표에 없었고 가린 실측에 두 건이 있었습니다. 그중 한 건에 세 번 모두 같은 조건의 가까운 합성 행이 생겼습니다. 아직 집단 내부의 관계를 확인하기에는 실제 사례가 적습니다.

## 세 데이터셋의 실험 결과

### 시나리오가 Type 1이 놓친 실제 사례를 채웠는가?

[통합 Type 2 실험](research/experiments/2026-12-28-expansion/)에서 초기 Type 1 1만 행이 놓친 저밀도 실측에 같은 수의 합성 행을 추가했습니다. 지정 복원에서는 602건 중 Type 2가 576건, 저밀도를 우선한 Type 1이 241건에 도달했습니다. 자체 제안에서는 각각 140건 중 139건과 65건이었습니다. 자체 제안의 139건 중 132건은 Shoppers입니다.

자체 제안 33개 중 14개 조건이 실제로 있었고 14개 모두 별도 Type 1 9만 행에도 있었습니다. 저밀도 우선 선택으로 저밀도 실측 도달은 136건에서 139건으로 늘고 전체 추가 도달은 310건에서 280건으로 줄었습니다. 새로운 행동 관계와 일관된 예측 개선은 확인하지 못했습니다.

[Credit](research/experiments/2026-12-28-expansion/figures/Credit.png) · [Adult](research/experiments/2026-12-28-expansion/figures/Adult.png) · [Shoppers](research/experiments/2026-12-28-expansion/figures/Shoppers.png) · [투영 전 평가](research/experiments/2026-12-28-expansion/results/summary.csv)

### 이전 설정에서 지정한 조합 복원과 미관측 집단 제안

[세 데이터셋 15개 분할](research/experiments/2026-12-28-verified-scenarios/)에서 2-A는 Type 1이 놓친 저밀도 실측 602건 중 564건, 같은 양을 더 뽑은 Type 1은 209건에 도달했습니다. 이 수는 과제별 실측 건수의 합입니다. 2-B는 33개 명세 중 14개가 가린 실측에 있었고 9개에서 세 번 모두 도달했습니다. 이 14개 조건은 Type 1의 별도 9만 행에도 있었습니다. [생성 후 검증](research/experiments/2026-12-28-verified-scenarios/verification.py)을 통과한 명세는 2-A 9개와 2-B 4개입니다. Type 1이 만들 수 없는 새 집단의 생성과 집단별 예측 개선은 입증하지 못했습니다.

[Credit](research/experiments/2026-12-28-verified-scenarios/figures/Credit.png) · [Adult](research/experiments/2026-12-28-verified-scenarios/figures/Adult.png) · [Shoppers](research/experiments/2026-12-28-verified-scenarios/figures/Shoppers.png) · [각 과제의 Type 1에 고정한 지도](research/experiments/2026-12-28-verified-scenarios/Shared_UMAP.pdf)

### 이전 설정에서 시나리오별로 연결을 조정한 15개 분할 실험

[기존 명세 72개 중 7개](research/experiments/2026-12-28-edges/results/comparison.csv)의 생성 방식을 바꿨습니다. 5개는 기존 관계를 조정했고 2개는 두 달 전 정보를 연결했습니다. 목표 관계의 최종 오차는 3.12%p에서 0.22%p로 줄었습니다. [미관측 집단 평가](research/experiments/2026-12-28-edges/results/summary.csv)의 반복 도달은 33개 중 9개로 같았습니다. [집단별 예측](research/experiments/2026-12-28-edges/results/tasks.csv)에서 뚜렷한 개선은 확인하지 못했습니다.

[Credit](research/experiments/2026-12-28-edges/figures/Credit.png) · [Adult](research/experiments/2026-12-28-edges/figures/Adult.png) · [Shoppers](research/experiments/2026-12-28-edges/figures/Shoppers.png)에서 위쪽은 가린 실측을 포함한 전체 원본이고, 아래쪽은 같은 원본에 합성 행을 겹친 그림입니다.

### 두 하위 유형을 분리한 15개 분할 실험

[전체 결과와 해석](research/experiments/2026-12-28-types/)에서 두 유형에 135,000행씩 배정했습니다. Type 2-B 33개 명세 중 14개의 조건이 가린 실측에 있었습니다. 같은 실측에 세 번 모두 도달한 것은 9개, 서로 다른 실측 두 건 이상에 반복 도달한 것은 4개입니다. 실측이 확인된 14개 모두 같은 조건을 기본 생성기도 만들 수 있었습니다. 시나리오가 제안한 행동이나 예측 효용은 아직 입증하지 못했습니다.

### 유형 분리 전의 군집과 시나리오별 복원

[연구 해석](research/experiments/2026-12-28-common/) · [실험 1·2·3 결과표](research/experiments/2026-12-28-common/REPORT.md) · [엑셀](research/experiments/2026-12-28-common/Results.xlsx) · [실측 군집](research/experiments/2026-12-28-common/clusters.pdf) · [메인 그림](research/experiments/2026-12-28-common/Joint_UMAP.pdf) · [전체 분할](research/experiments/2026-12-28-common/Joint_UMAP_all.pdf) · [표시 전환 HTML](research/experiments/2026-12-28-common/Joint_UMAP.html)

![새 분할에서 실측 학습표 위에 Type 1과 Type 2를 겹친 공동 UMAP](research/experiments/2026-12-28-common/figures/Joint_UMAP.png)

회색은 실측 학습표, 파란 원은 Type 1, 보라색 마름모는 Type 2입니다. 두 합성표는 각각 1만 행입니다. 왼쪽은 군집화에 쓴 특성, 오른쪽은 실측표와 합성표에 공통인 설명 변수를 사용했습니다. 오른쪽 Credit에는 사후 시각화용 9월 자료가 들어갑니다. Adult와 Shoppers의 양쪽은 같은 열을 사용하며 전처리와 거리 함수 등이 다릅니다. 저밀도 후보를 먼저 선택한 별도 그림이므로 분리된 모양만으로 성능을 판단하지 않습니다.

기본 평가에서는 시드마다 3천 행을 생성했습니다. 15개 분할 평균 복원율은 Type 1이 10.95%, 같은 조건의 Type 1을 재추출하면 3.18%, Type 2가 6.25%였습니다. 집단별 예측에서 Type 2를 추가한 방법이 네 대조군 모두를 앞선 과제는 한 개였고, Type 1 대비 차이의 95% 구간은 0을 포함했습니다. 이번 실험에서는 대화 안의 LLM이 분할별 학습 요약을 바탕으로 제안과 검토를 수행했습니다. [이전 특성 구성과 민감도 점검](research/experiments/2026-12-28-main-umap/)도 보존했습니다.

### Type 1이 드문 영역에 합성 행을 추가한 경우

[2만 행 실험과 해석](research/experiments/2026-12-27-low-density/) · [밀도별 색상 PDF](research/experiments/2026-12-27-low-density/Main_20000.pdf) · [밀도를 고려하지 않은 비교 그림](research/experiments/2026-12-27-low-density/No_density_selection.pdf) · [네 방법 비교](research/experiments/2026-12-27-low-density/Density_comparison.pdf)

![세 데이터셋의 실제 학습표와 합성표 비교](research/experiments/2026-12-27-low-density/figures/Main_20000.png)

왼쪽은 실제 학습표입니다. 오른쪽은 Type 1 1만 행과 Type 2 1만 행입니다. 고정된 Type 1 지도에서 저밀도인 곳에 놓인 Type 2는 초록색, 나머지 Type 2는 보라색입니다. 학습표와 전 열이 같은 Type 2 행은 0건입니다. 이 그림은 저밀도 영역을 우선해 표본을 고른 결과입니다. 세 사례 모두 같은 시나리오에서 밀도를 고려하지 않고 뽑았을 때 가린 실측을 더 넓게 복원했습니다.

### 학습표마다 세 가지 상황을 먼저 제안한 15개 분할 실험

[최근 실험과 해석](research/experiments/2026-12-27-verified/) · [Type 1 좌표 고정 UMAP 19쪽](research/experiments/2026-12-27-verified/SJDS_verified_UMAP.pdf) · [결과표 16개 시트](research/experiments/2026-12-27-verified/SJDS_verified_results.xlsx)

**상황을 먼저 제안한 실험**　학습 통계로 구체화한 45개 제안 중 41개를 생성했습니다. 학습표에서 보지 못한 세 조건의 교집합 8개는 모두 가린 실측에 있었습니다. 그러나 8개 모두 기본 합성에서도 드물게 나왔습니다. [설명에서 직접 점검할 수 있었던 6개](research/experiments/2026-12-27-verified/results/narrative.csv)는 통계로 추가한 맥락을 제외하면 학습표에 이미 있었습니다.

| 데이터셋 | Type 1 복원율 | 같은 조건 Type 1 재추출 | Type 2 시도 복원율 | Type 2 정밀도 |
|---|---:|---:|---:|---:|
| [Adult](research/experiments/2026-12-27-verified/figures/Adult_overview.png) | 9.68% | 5.22% | 6.40% | 45.00% |
| [Credit](research/experiments/2026-12-27-verified/figures/Credit_overview.png) | 7.01% | 3.05% | 7.56% | 15.80% |
| [Shoppers](research/experiments/2026-12-27-verified/figures/Shoppers_overview.png) | 9.15% | 9.50% | 22.41% | 8.52% |
| 평균 | 8.61% | 5.92% | 12.12% | 23.11% |

집단별로 동일한 수의 합성 행을 생성한 결과입니다. 학습에서 관측된 조건도 포함합니다. 기본 Type 1보다 복원율이 높았던 분할은 6/15개였습니다. [정보·상품 열람이 많은 재방문](research/experiments/2026-12-27-verified/figures/Shoppers_shared_5.png)을 제외하면 평균이 9.12%에서 8.04%로 하락했습니다. 집단별 예측에서 네 비교군을 모두 앞선 한 건은 기본 대비 차이의 95% 구간이 0을 포함했습니다. 새 집단 고유의 관계와 예측 효용은 아직 확인하지 못했습니다.

### 이전 실험 · LLM이 세 조건을 모두 지정한 경우

[실험과 해석](research/experiments/2026-12-27-open/) · [공유 UMAP 19쪽](research/experiments/2026-12-27-open/SJDS_shared_UMAP.pdf) · [실험 결과표](research/experiments/2026-12-27-open/SJDS_open_results.xlsx)

**완성된 후보를 주지 않은 실험**　기존 벤치마크에서 Ours인 Adaptive DAG를 다시 실행했습니다. 군집 실험에서는 GPT가 45개 조건을 제안했고 39개를 실행했습니다. 학습 0건인 조건은 7개였습니다. 서로 모순된 조건 한 개를 제외한 6개 모두 가린 실측에서도 관측되지 않았습니다. 이번 실험에서 새로운 집단의 실재를 검증하지 못했습니다.

| 데이터셋 | Type 1 복원율 | 같은 조건 Type 1 재추출 | Type 2 시도 복원율 | Type 2 정밀도 |
|---|---:|---:|---:|---:|
| [Adult](research/experiments/2026-12-27-open/figures/Adult_overview.png) | 9.68% | 2.34% | 2.52% | 4.86% |
| [Credit](research/experiments/2026-12-27-open/figures/Credit_overview.png) | 7.01% | 0.37% | 1.77% | 2.49% |
| [Shoppers](research/experiments/2026-12-27-open/figures/Shoppers_overview.png) | 9.15% | 9.62% | 27.86% | 8.86% |
| 평균 | 8.61% | 4.11% | 10.72% | 5.41% |

분할마다 Type 1으로만 UMAP을 학습하고 좌표를 고정한 뒤 Type 2와 실측을 투영했습니다. 복원율은 원래 특성 공간에서 계산했습니다. 집단별 과제 15개 중 3개에서 네 비교군을 앞섰지만 모두 학습에 있던 조건이고 Type 1과의 차이에 대한 95% 구간이 0을 포함했습니다.

### 이전 실험 · 통계적으로 만든 후보에서 세 개를 고른 경우

[미팅 메모](research/experiments/2026-12-27-relations/MEETING.md) · [15쪽 발표 자료](research/experiments/2026-12-27-relations/SJDS_meeting.pdf) · [23개 시트 결과표](research/experiments/2026-12-27-relations/SJDS_tables.xlsx) · [UMAP과 재현 절차](research/experiments/2026-12-27-relations/) · [직전 단일 가설 실험](research/experiments/2026-12-27-conditional-groups/)

**기존 분포 재현**　[기존 비교표](research/experiments/2026-12-27-relations/results/benchmark.csv)에서 Ours는 Adaptive DAG입니다. CTGAN, TVAE, TabDDPM과 같은 벤치마크에서 측정한 수치를 재사용했습니다.

**가린 실측에서 확인된 조건**　다섯 집단을 하나씩 가리고 학습표의 집계만으로 세 가지 가설을 미리 선택했습니다. 45개 중 학습표에 없던 14개 조건은 모두 가린 실측에 있었습니다. 이 중 직전 세 제안에 없었던 두 조건에 해당하는 사람은 [Credit 1,434명](research/experiments/2026-12-27-relations/figures/Credit_case.png), [Adult 162명](research/experiments/2026-12-27-relations/figures/Adult_case.png)이었습니다. Type 1도 14개 조건을 드물게 생성했고 선택하지 않은 미관측 후보 5개도 모두 실측에 존재했습니다.

[후보 선택 사후 비교](research/experiments/2026-12-27-relations/SELECTION.md)에서 학습표별 후보 열 개 중 기존 통계 순서로 앞 세 개를 고르면 미관측 조건 17개가 모두 가린 실측에 있었습니다. 이 기준에서 GPT의 추가 이득은 확인되지 않았습니다.

**가린 집단 전체 복원**　가설 하나에만 집중하던 방식에서 학습 근거에 따라 세 가설에 생성량을 배분하는 방식으로 바꿨습니다. 가설마다 변수 관계 하나를 생성에 반영하고 다른 하나는 검증용으로 남겼습니다.

| 데이터셋 | Type 1 커버리지 | 직전 한 가설 | 이번 세 가설 | 직전 정밀도 | 이번 정밀도 |
|---|---:|---:|---:|---:|---:|
| Adult | 9.68% | 10.41% | 12.43% | 94.97% | 46.47% |
| Credit | 7.01% | 2.05% | 5.87% | 21.98% | 8.60% |
| Shoppers | 9.15% | 36.90% | 50.31% | 53.20% | 38.71% |
| 평균 | 8.61% | 16.45% | 22.87% | 56.72% | 31.26% |

**한계**　세 가설을 합친 표에는 학습에서 이미 관측한 조건도 포함됩니다. 학습에서 0건인 조건에 배정한 행은 전체의 21.06%였고, [이 행만으로 측정한 평균 커버리지](research/experiments/2026-12-27-relations/results/contribution.csv)는 12.35%였습니다. 해당하는 제안이 없는 다섯 분할은 0으로 계산했습니다. 검증할 수 있었던 미관측 조건 9개 중 GPT가 추가 관계의 변화 방향을 맞힌 경우는 2개였습니다. 집단별 예측 15개 중 3개에서 Type 2가 네 비교군을 앞섰으나 세 경우 모두 Type 1과의 차이에 대한 95% 구간이 0을 포함했습니다.

## 저장소 구조

```text
scenario-tab/
├── research/
│   ├── README.md                # 연구 질문과 현재 합의한 설계
│   ├── METHOD.md                # 시나리오 명세, 목표 모형과 구현 범위
│   ├── SCENARIO_TEMPLATE.md     # 가설별 근거와 검증 기준
│   ├── UPDATES.md               # 연구 결정과 변경 이유
│   ├── experiments/             # 실험별 코드, 설정, 집계표와 보고서
│   │   ├── 2026-12-27-open/
│   │   ├── 2026-12-27-relations/
│   │   ├── 2026-12-27-conditional-groups/
│   │   └── 2026-12-27-credit/
│   │       ├── replay/          # 학습표별 GPT 제안과 재현 코드
│   │       └── verify_results.py
│   ├── sources/                 # 연구 설계 원문
│   └── archive/                 # 이전 실험 안내와 미팅 자료
├── sjds/                        # 데이터 읽기와 변수 처리
├── sjds_dag/                    # Adaptive DAG 생성기와 기존 방법 비교
├── sjds_cluster/                # 이전 군집 가림 실험과 변수 의존 관계
├── sjds_utility/                # 집단 탐색 및 연체 예측 비교
├── sjds_feedback/               # 직접 생성과 통계 피드백 실험
└── AGENTS.md                    # 연구 기록을 읽고 갱신하는 절차
```

[실험 전체 목록](research/experiments/README.md) · [연구 변경 이력](research/UPDATES.md) · [초기 모델과 이전 성능표](research/archive/previous-overview.md)

## 설치

```bash
git clone https://github.com/sujin809/scenario-tab.git
cd scenario-tab
```

저장된 결과는 Python 표준 라이브러리만으로 확인할 수 있습니다. 저장된 시나리오를 이용해 Credit 실험을 재현하려면 Linux에서 Python 3.12 환경을 준비합니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r research/experiments/2026-12-27-credit/replay/requirements.txt
```

## 설정

- **입력 데이터** — [UCI 대만 신용카드 고객 데이터](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)의 원본 엑셀 파일을 `data/default.xls`에 둡니다. 열 이름이 두 번째 행에 있는 원본 형식을 사용합니다.
- **시나리오** — [저장된 학습표별 집계와 GPT 응답](research/experiments/2026-12-27-credit/replay/plans/)을 사용합니다. 재현에는 API 키나 유료 호출이 필요하지 않습니다.
- **한글 보고서** — 그림과 PDF를 다시 만들 때는 Noto Sans CJK 글꼴을 사용합니다. Ubuntu에서는 `fonts-noto-cjk` 패키지에 들어 있습니다.

## 사용 방법

### 세 데이터셋 결과 확인

[현재 결과의 공개 수치와 그림 검사](research/experiments/2026-12-28-expansion/reproduce.md)

    python3 research/experiments/2026-12-28-expansion/verify.py

[이전 시나리오별 연결 변경 실험](research/experiments/2026-12-28-edges/)의 공개 수치와 그림을 검사합니다.

    python3 research/experiments/2026-12-28-edges/verify.py

저장된 실험의 분할 수, 가설, 생성 예산과 집계 수치를 확인합니다. [전체 재현 환경과 실행 방법](research/experiments/2026-12-27-verified/README.md)

    python3 research/experiments/2026-12-27-verified/verify.py
    python3 research/experiments/2026-12-27-open/verify_open.py

    python3 research/experiments/2026-12-27-relations/verify.py
    python3 research/experiments/2026-12-27-conditional-groups/verify.py
    python3 research/experiments/2026-12-27-interaction/verify.py
    python3 research/experiments/2026-12-27-three-tables/verify.py

### 이전 Credit 결과 확인

저장소 루트에서 실행합니다. 원본 데이터 없이 다섯 번의 분할과 합성표 120개의 커버리지를 집계해 저장된 비교표와 대조합니다.

```bash
python3 research/experiments/2026-12-27-credit/verify_results.py
```

### 학습표별 시나리오 생성 실험 재현

```bash
study=research/experiments/2026-12-27-credit
R="$PWD" D="$PWD/data/default.xls" bash "$study/replay/run.sh"
python "$study/verify_results.py" --results "$study/replay/audit"
```

각 학습표에서 제안 다섯 개와 비교 방법 세 개를 같은 후보로 평가합니다. 새 집계는 `replay/audit/`, 생성한 보고서는 `replay/output/`에 저장합니다. 실험 당시의 [집계표](research/experiments/2026-12-27-credit/replay/results/)는 그대로 유지됩니다.

### 이전 실험 재현

[한 가지 가설을 모든 학습표에 적용한 경우](research/experiments/2026-12-27-credit-fixed/) · [행동이 비슷한 집단에 서로 다른 예측 과제를 배정한 경우](research/experiments/2026-12-27-credit-tasks/) · [세 데이터셋에서 기존 분포를 재현한 경우](sjds_dag/)

## 주요 실행 옵션

| 옵션 또는 환경 변수 | 설명 | 기본값 |
|---|---|---|
| `--results` | 검증할 집계표 폴더 | `replay/results/` |
| `R` | 저장소 루트의 절대 경로 | 재현 시 지정 |
| `D` | Credit 원본 엑셀 파일의 절대 경로 | 재현 시 지정 |
| `F` | 보고서를 저장할 폴더 | `replay/output/` |

## 이전 Credit 단일 실험 결과

**기존 분포 재현**　이전 Credit 실험에서 Adaptive DAG로 10,000행을 생성했습니다. 변수 쌍의 평균 분포 차이는 0.0463, 실측·합성 판별 AUC는 0.6386이었습니다. 합성표로 학습한 채무불이행 예측 모델은 실측 평가표에서 AUC 0.7692, F1 0.4628을 기록했습니다. [세 데이터셋의 방법별 비교표](research/experiments/2026-12-27-interaction/results/benchmark.csv)

**가린 집단 복원**　각 학습표에서 GPT-4.1-mini가 시나리오 다섯 개를 제안했습니다. 아래 수치는 각 군집에서 세 번의 생성 결과를 평균한 뒤 다섯 군집에 같은 가중치를 준 값입니다.

| 합성 행을 선택한 방법 | 가린 고객 중 가까운 합성 이웃이 생긴 비율 |
|---|---:|
| 기존 집단 재현 | 17.9% |
| 모든 학습표에 높은 사용률과 일부 납부 가설 적용 | 18.5% |
| 학습표별로 GPT가 평가 전에 추천한 첫 번째 가설 적용 | 17.3% |
| 학습표별로 다섯 가설의 추출 가중치를 평균해 적용 | 18.1% |
| 평가 결과를 본 뒤 군집별로 가장 잘 맞은 가설 선택 | 25.4% |

사전 추천이 가장 넓게 커버한 경우는 다섯 집단 중 한 번이었습니다. **25.4%는 평가 정답을 확인한 뒤 선택한 탐색 결과**입니다. 모든 제안의 행동 조건을 만족하는 고객이 학습표에도 있었으므로 새로운 집단이 형성됐는지 추가 검증이 필요합니다.

**집단별 예측 효용**　연체가 반복된 집단에서 8월에 잔액을 이월한 고객 중 9월 연체 위험이 높다고 예측한 100명을 확인했습니다. 실제 연체자는 실측만 학습했을 때 16명, 실측 재추출 또는 기존 집단 합성을 추가했을 때 각각 19명, GPT 사전 1순위 가설을 반영한 표를 추가했을 때 21명이었습니다. 기존 집단 합성 대비 차이의 95% 구간은 −3명에서 +8명으로, 일관된 개선을 입증하기에는 근거가 부족합니다.

[실험 해석과 한계](research/experiments/2026-12-27-credit/README.md) · [가설별 비교표](research/experiments/2026-12-27-credit/comparison.csv) · [상세 보고서](research/experiments/2026-12-27-credit/replay/reports/Credit_GPT_Scenarios.pdf)

## 관련 연구

- [CTGAN](https://arxiv.org/abs/1907.00503) — 조건부 생성적 적대 신경망으로 연속형 변수와 범주형 변수가 함께 있는 표를 합성합니다.
- [TabDDPM](https://proceedings.mlr.press/v202/kotelnikov23a.html) — 확산 모형을 혼합 자료형을 갖는 정형 데이터에 적용합니다.
- [TabKG](https://github.com/Yunbo-max/TabKG) — 언어 모델이 제안한 열 간 관계를 실제 데이터로 검증하고, 그 관계를 합성 과정에 반영합니다.

## 인용

현재는 연구용 구현입니다. 실험 결과를 인용할 때는 저장소 주소와 사용한 커밋, 실험 폴더를 함께 기재해 주세요.

```bibtex
@misc{sjds2026,
  title = {{SJDS} 관측된 변수 간 관계를 바탕으로 새로운 집단을 제안하고 정형 데이터를 합성하는 방법},
  year  = {2026},
  url   = {https://github.com/sujin809/scenario-tab}
}
```

## 라이선스

저장소에 별도의 소프트웨어 라이선스가 명시되어 있지 않습니다. 데이터의 이용 조건은 각 원본 배포처를 따릅니다.
