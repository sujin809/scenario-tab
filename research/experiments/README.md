# 실험 기록

[현재 연구 설계](../../README.md) · [결정과 변경 이유](../UPDATES.md) · [방법론](../METHOD.md)

가설을 일관된 집단으로 생성할 수 있는지, 실제 표에서 가린 집단을 포괄하는지, 그 집단에서 필요한 예측에 도움이 되는지를 나눠 기록한다. 아래 표는 최근 실험부터 정리했다.

## 가린 군집마다 Type 2를 9만 행씩 만들고 하나의 지도에서 비교한 경우

[군집별 실험 설정과 결과](2026-12-29-coherence/scale.md) · [Joint UMAP](2026-12-29-coherence/Joint_UMAP_90000.pdf) · [군집별 대조 15쪽](2026-12-29-coherence/Joint_UMAP_by_group.pdf) · [처음 군집을 정한 지도](2026-12-29-coherence/Original_UMAP_90000.pdf) · [공개 집계](2026-12-29-coherence/results/joint_90000.csv)

[가설과 명세를 개선한 실험 1·2](2026-12-29-coherence/)에서 정한 여섯 명세를 유지했다. 3만 행과 9만 행을 비교해 원래 변수에서 추가로 복원한 실제 사례는 Credit 1,372건, Adult 572건, Shoppers 1,223건이었다.

## 같은 Type 2가 학습표와 얼마나 다른지 확인한 경우

[두 UMAP 비교](2026-12-29-train-overlap/Compare_UMAP.pdf) · [Shoppers에서 신규 방문 군집을 가린 예시](2026-12-29-train-overlap/Shoppers_example.pdf) · [분할별 수치](2026-12-29-train-overlap/results/folds.csv) · [해석과 한계](2026-12-29-train-overlap/)

이전 15개 분할의 합성 행을 바꾸지 않고 투영 방식에 따라 학습 행과 섞이는 정도가 달라지는지 확인했다. 가린 실제 행의 복원율과 합성 행이 실제 복원에 기여한 비율을 분리했다.

## Shared UMAP의 같은 다섯 군집을 하나씩 제외하고 새로 생성한 경우

[결과와 실제 사례](2026-12-29-joint-mask/) · [전체 지도](2026-12-29-joint-mask/Type2_UMAP.pdf) · [군집별 전체 지도 15쪽](2026-12-29-joint-mask/Type2_by_group.pdf) · [분할과 검증 기준](2026-12-29-joint-mask/protocol.md)

가린 실제 군집과 나머지 네 군집으로 생성한 Type 2 전체를 비교했다. 전체 지도에서 가까운 실측 비율과 원래 변수에서 복원한 비율을 따로 기록했다.

## Shared UMAP에서 실측을 다섯 군집으로 다시 나눈 경우

[실측의 대표 특징](2026-12-29-joint-regions/Profiles.pdf) · [생성 위치와 추가 복원 위치](2026-12-29-joint-regions/Locations.pdf) · [군집별 집계](2026-12-29-joint-regions/Shared_regions.pdf) · [해석과 한계](2026-12-29-joint-regions/)

기존 대표 그림의 좌표와 합성 행은 그대로 두고 실측의 집단별 특성을 비교했다. 군집 경계는 사후에 정했으므로 실제 복원 수는 기존에 가린 실측에만 집계했다.

## 3만 행에서 Type 2 시나리오를 늘린 경우

[설정과 결과](2026-12-29-diverse/) · [Joint UMAP](2026-12-29-diverse/Joint_UMAP.pdf) · [15개 군집](2026-12-29-diverse/Clustering_UMAP.pdf) · [확대 비교](2026-12-29-diverse/Compare_clusters.pdf) · [Type 1 겹침 분석](2026-12-29-diverse/type1.md)

같은 Type 1을 사용하고 기존 Type 2의 절반을 분할마다 5~6개 새 시나리오로 대체했다. Type 2만 도달한 실측이 12개 군집에서 증가했고 2개에서 같았으며 1개에서 감소했다. [분할별 전체 도달](2026-12-29-diverse/results/result.csv)과 [해당 조건으로 직접 복원한 실측](2026-12-29-diverse/results/specific.csv)을 나눠 집계했다.

## 생성량을 늘렸을 때 Type 2만 도달한 실측

[실험과 해석](2026-12-29-volume/) · [군집 좌표에서 9천 행과 3만 행 비교](2026-12-29-volume/Cluster_zoom.pdf) · [기존 대표 좌표에서 네 번째 열 수정](2026-12-29-volume/Only_Type2_shared.pdf) · [총 생성량을 맞춘 비교](2026-12-29-volume/results/budget.csv)

15개 분할의 기존 시나리오를 고정했다. Type 2의 누적 도달 수와 Type 1이 놓치고 Type 2만 도달한 수를 구분했다. 두 유형을 동시에 늘리면 후자는 Credit에서 줄고 Adult와 Shoppers에서 늘었다.

## 기존 Shared UMAP에 가린 군집 추가

[그림과 좌표 검산](2026-12-28-shared-masks/) · [원래 두 칸에 가린 군집 표시](2026-12-28-shared-masks/Overlay_Shared_UMAP.pdf) · [다섯 군집의 위치](2026-12-28-shared-masks/Clusters_Shared_UMAP.pdf) · [군집별 도달 결과](2026-12-28-shared-masks/Five_masks_Shared_UMAP.pdf)

대표 UMAP의 기존 좌표를 고정하고 가린 실측과 다른 분할의 합성 행을 추가로 투영했다. 대표 그림은 유형별 1만 행, 다섯 군집 비교는 분할마다 유형별 9천 행이다. 학습표와 생성 결과는 직전 실험과 같다.

## 관측 시나리오를 제안한 Type 1과 기존 Type 2 비교

[방법과 실험 1·2·3](2026-12-28-observed/) · [학습표별 선택](2026-12-28-observed/results/scenario_profiles.csv) · [공통 대상 비교](2026-12-28-observed/results/on_same_targets.csv) · [결과표](2026-12-28-observed/Results.xlsx) · [다섯 군집 UMAP](2026-12-28-observed/Five_masks_UMAP.pdf)

57개 학습표에서 관측 시나리오를 새로 제안하고 Adaptive DAG로 Type 1을 생성했다. Type 2의 생성 행과 검증은 동결했다. 자체 제안 조건에 해당한 가린 실측 674건에서 이전 Type 1은 309건, 새 Type 1은 33건, Type 2는 595건에 도달했다. Shoppers의 주말 재방문 사례가 대부분을 차지한다.

## Type 1 시나리오 입력 점검

[실험별 입력, Credit 예시와 검산 코드](2026-12-28-type1-audit/)　기존 벤치마크의 관측 시나리오 재사용과 군집 실험의 기본 Adaptive DAG 대조군을 구분했다. 새 생성 실험은 수행하지 않았다.

## 가린 군집 전체에서 Type 2가 도달한 실측

[15개 군집의 도달 수와 기준](2026-12-28-masked-umap/) · [기존 좌표에서 가린 집단 구분](2026-12-28-masked-umap/Masked_real_UMAP.pdf) · [다섯 군집을 하나씩 가린 UMAP](2026-12-28-masked-umap/Five_masks_UMAP.pdf) · [군집별 확대본](2026-12-28-masked-umap/Per_fold_UMAP.pdf)

통합 Type 2 실험에서 저장한 합성 행을 사용했다. 다섯 군집을 비교할 때는 원래 군집을 나눈 실측 좌표를 고정했다. 시나리오 조건과 무관하게 가린 군집 전체에서 Type 1과 Type 2가 도달한 실측을 구분했다.

## 하나의 Type 2로 분포를 확장하는 실험

[현재 설정과 실험 1·2·3](2026-12-28-expansion/) · [엑셀](2026-12-28-expansion/Results.xlsx) · [공유 UMAP](2026-12-28-expansion/Shared_UMAP.pdf) · [투영 전 분리도](2026-12-28-expansion/results/density.csv)

기존 두 하위 유형을 지정 복원과 자체 제안이라는 평가 과제로 나눴다. 저밀도 우선 Type 1 및 밀도 선택 전 시나리오와 비교한다. 실제 사례 도달과 생성 후 행동 검증, 예측 이득을 구분한다.

## 지정한 조합의 저밀도 복원과 미관측 집단 제안, 생성 후 검증

[직전 설정과 실험 1·2·3](2026-12-28-verified-scenarios/) · [엑셀](2026-12-28-verified-scenarios/Results.xlsx) · [공유 UMAP](2026-12-28-verified-scenarios/Shared_UMAP.pdf) · [전체 원본을 함께 본 그림](2026-12-28-verified-scenarios/All_real_UMAP.pdf)

2-A 39개 과제의 저밀도 실측 추가 도달, 2-B 33개 명세의 실제 존재와 반복 도달, 가설별 생성 후 판정과 집단별 예측을 분리했다.

## 실제로 있던 조합을 통째로 가린 뒤 지정한 집단을 복원하는 2-A 변경안

[질문과 결과](2026-12-28-masked-type2a/) · [검증 방식](2026-12-28-masked-type2a/protocol.md) · [분할별 39개 명세](2026-12-28-masked-type2a/results/conditions.csv) · [조건이 일치한 Type 1과의 비교](2026-12-28-masked-type2a/results/matched.csv)

기존 2-A의 각 조건을 별도로 가린 뒤 나머지 열의 분포를 검증한다. 이전 실험에서 이미 선택한 조건을 지정한 과제다. LLM이 스스로 그 집단을 제안했는지는 기존 2-B에서 별도로 검증한다.

## Type 1이 놓친 실제 사례를 Type 2가 추가로 복원했는지 점검

[결과와 해석](2026-12-28-coverage-views/) · [투영별 UMAP](2026-12-28-coverage-views/Shared_UMAP.pdf) · [가린 집단 15개 비교](2026-12-28-coverage-views/figures/groups.png) · [생성 조건 대조](2026-12-28-coverage-views/results/matching_conditions.csv)

고정한 생성 표본을 사용했다. 세 데이터셋 모두 Type 2가 Type 1의 저밀도 영역에 더 많이 들어갔다. 추가 실측 복원 건수는 15개 분할 중 3개에서 같은 양의 Type 1을 더한 경우보다 많았다. 시나리오와 실측의 조건까지 대조하고 분할당 Type 1을 11만 행으로 늘린 경우도 별도로 기록했다.

## 시나리오별로 기존 연결 조정과 직접 연결 추가를 검토한 실험

[실험 결과](2026-12-28-edges/) · [방법](2026-12-28-edges/protocol.md) · [변경한 사례](2026-12-28-edges/results/comparison.csv) · [4칸 UMAP](2026-12-28-edges/Joint_UMAP_by_dataset.pdf) · [엑셀](2026-12-28-edges/Results.xlsx)

## 관측 집단 확장과 미관측 조건 생성의 분리

[미팅 자료 위치](2026-12-28-types/) · [기본 생성](2026-12-28-types/results/benchmark.csv) · [부분집단 평가](2026-12-28-types/results/summary.csv) · [집단별 예측](2026-12-28-types/results/tasks.csv) · [UMAP](2026-12-28-types/Joint_UMAP_by_dataset.pdf)

## 행동 관계를 다시 명세한 실험

[세 문장 비교](2026-12-28-specification/) · [세 실험과 결과](2026-12-28-aligned/) · [고유 입력 수를 맞춘 비교](2026-12-28-aligned/results/exact_budget.csv)

## 가린 군집의 일부에 반복해서 도달했는가?

[실험 설계와 사후 점검](2026-12-28-partial/) · [개별 값과 쌍이 남는 부분집단](2026-12-28-partial/patterns.csv) · [거리와 세 조건의 동시 일치](2026-12-28-partial/intersections.csv) · [사전 명세별 결과](2026-12-28-partial/cohorts.csv)

같은 실측에 반복해서 도달하는지 기존 15개 분할에서 재측정했다. 전체 군집 복원율을 보조로 두고 사전 시나리오와 일치하는 부분집단을 우선 확인한다.

## 공통 특성으로 다시 나눈 15개 군집 가리기 실험

[설계와 해석](2026-12-28-common/) · [세 실험 전체 표](2026-12-28-common/REPORT.md) · [엑셀](2026-12-28-common/Results.xlsx) · [실측 다섯 군집](2026-12-28-common/clusters.pdf) · [메인 그림](2026-12-28-common/Joint_UMAP.pdf) · [전체 공동 UMAP](2026-12-28-common/Joint_UMAP_all.pdf)

시점과 스키마를 기준으로 선택한 설명 변수로 군집과 과제를 다시 구성했다. 3천 행 주 실험과 별도 2만 행 그림을 구분해서 제시한다. 제안과 검토는 한 대화에서 진행했다.

## 이전 분할의 실측 분포와 특성 민감도

[특성 선정과 평가 방법](2026-12-28-main-umap/) · [메인 그림](2026-12-28-main-umap/Joint_UMAP.pdf) · [발표용 세 장](2026-12-28-main-umap/Joint_UMAP_by_dataset.pdf) · [집단별 표시 전환](2026-12-28-main-umap/Joint_UMAP.html) · [특성 수에 따른 복원율](2026-12-28-main-umap/coverage.csv)

기존 2만 행을 유지해 군집에 쓴 특성과 모든 공통 설명 변수를 나란히 표시했다. 동일한 합성표를 두고 이웃을 찾는 특성을 바꿨을 때 Adult 대표 사례에서 복원율 순위가 바뀌었다.

## 같은 표를 다른 UMAP으로 그린 경우

[분할과 좌표 대조](2026-12-27-umap-layout/) · [Type 1 고정본](2026-12-27-umap-layout/Shared_UMAP.pdf) · [공동 학습본](2026-12-27-umap-layout/Joint_UMAP.pdf) · [Credit·Adult·Shoppers의 2행 3열 비교](2026-12-27-umap-layout/Same_rows_different_UMAPs.pdf)

세 사례에서 실측과 기존 Type 1 3천 행의 좌표를 6천 행 그림과 대조했다. 실제로 좌표가 같았다. Credit의 같은 2만 행을 기존 15개 특성으로 공동 투영하면 저밀도에 놓인 Type 2가 79.15%에서 99.56%로 달라졌다. 이 결과는 시각화 방식에 따른 차이를 보여준다.

## 고정된 Type 1 지도에서 저밀도 영역을 우선 배정한 경우

[2만 행 결과](2026-12-27-low-density/) · [메인 그림](2026-12-27-low-density/Main_20000.pdf) · [네 방법 비교](2026-12-27-low-density/Density_comparison.pdf) · [직전 6천 행과 전 열 일치 검사](2026-12-27-main-umap/)

데이터셋별 한 분할에 Type 1과 Type 2를 각각 1만 행 배정했다. 세 사례 모두 Type 2가 저밀도에 더 많이 놓였지만 같은 명세로 저밀도를 우선하지 않은 경우보다 실제 집단 복원율이 낮았다.

## 상황을 먼저 제안하고 학습 통계로 맥락을 정한 경우

[설계와 결과](2026-12-27-verified/) · [유형별 수식](../SCENARIO_TYPES.md) · [Type 1 고정 UMAP](2026-12-27-verified/SJDS_verified_UMAP.pdf) · [결과표](2026-12-27-verified/SJDS_verified_results.xlsx)

세 데이터셋 15개 분할에서 GPT의 45개 중 41개를 생성했다. 학습에서 보지 못한 8개 조건은 모두 가린 실측에서 관측됐다. 같은 조건의 기본 합성과 비교한 신규성, 처음 설명한 상황 자체의 미관측 여부와 예측 효용은 확인되지 않았다.

## LLM이 완성된 집단 후보 없이 상황을 제안한 경우

[설계와 결과](2026-12-27-open/) · [Type 1 고정 UMAP](2026-12-27-open/SJDS_shared_UMAP.pdf) · [집단별 표](2026-12-27-open/SJDS_open_results.xlsx)

세 데이터셋의 같은 15개 분할에서 GPT가 제안한 45개 중 39개로 생성했다. 학습에서 관측하지 못한 조건은 가린 실측에서도 확인되지 않았다. Type 1보다 가린 실측을 넓게 복원한 세 경우는 모두 Shoppers였다.

## 시나리오 후보를 고를 때 GPT가 필요한지 확인

[Credit 후보 생성 과정과 통계 순서 비교](2026-12-27-relations/SELECTION.md)에서 같은 수를 골랐을 때 학습 관측이 0이고 가린 실측에 있는 조건은 통계 순서 17개, GPT 14개였다. 이전 실험의 후보를 사용한 사후 점검이다.

## 학습표에 없던 집단의 실재와 두 변수의 관계를 확인한 실험

[미팅 메모](2026-12-27-relations/MEETING.md) · [15쪽 발표 자료](2026-12-27-relations/SJDS_meeting.pdf) · [23개 시트 결과표](2026-12-27-relations/SJDS_tables.xlsx) · [조건과 검증](2026-12-27-relations/)

세 가설을 혼합해 실제 집단 전체의 커버리지가 22.87%가 됐다. 학습표에 없던 14개 조건은 모두 가린 실측에서 발견됐다. GPT가 추가로 예측한 관계의 방향은 9개 중 2개에서 일치했다.

## 시나리오를 만족하는 집단 전체를 생성하고 같은 조건의 기본 합성과 비교

[방법·도표·재현](2026-12-27-conditional-groups/) · [35쪽 보고서](2026-12-27-conditional-groups/SJDS_results.pdf) · [17개 시트 결과표](2026-12-27-conditional-groups/SJDS_tables.xlsx)

사전 1순위 중 학습에 없던 10가지 조건은 모두 가린 실측에서 확인됐다. Type 1도 전부 드물게 만들었다. 같은 조건의 Type 1을 반복한 3천 행과 Type 2를 새로 생성한 3천 행은 해당 실측의 46.28%, 95.79%를 복원했다. 반복 전 행 수까지 맞추면 46.28%, 46.18%였다. 원본 행 일치 검사와 예측 결과를 포함했다.

## 세 조건의 쌍별 빈도를 유지한 시나리오 생성

[실험 설명과 UMAP](2026-12-27-interaction/) · [16쪽 보고서](2026-12-27-interaction/SJDS_results.pdf) · [비교표](2026-12-27-interaction/SJDS_tables.xlsx)

학습표의 관계로 세 조건을 함께 충족하는 집단을 제안했다. 사전 1순위로 가린 집단 전체 커버리지가 기본 합성보다 오른 경우는 11/15였다. 학습에서 보지 못했으나 가린 실측에서 확인된 8개 조건 중 7개에서 해당 실측을 더 넓게 복원했다. 기본 생성기도 8개 조건을 적어도 한 번 생성했다. Credit의 첫 제안들은 실측에 없었다. 예측 효용과 독자적인 집단 발견은 미입증이다.

## 세 데이터셋의 기본 재현·집단 복원·예측 효용

[실험 전체 해설](2026-12-27-three-tables/) · [보고서](2026-12-27-three-tables/SJDS_results.pdf) · [세부 비교표](2026-12-27-three-tables/SJDS_tables.xlsx) · [UMAP 그림](2026-12-27-three-tables/figures/)

다섯 실측 집단을 하나씩 가리고 학습표마다 GPT가 가설 세 개를 제안했다. Adaptive DAG에서 생성할 때 노드 확률을 바꿨다. 1순위 가설의 조건 충족률은 15개 분할 모두 증가했으며 커버리지가 높아진 경우는 3개였다. 과거 후보 추출 실험과 행 수, 제안 범위, 기본 생성기 보정 방식이 다르다.

## 기존 집단의 비중을 높인 효과 구분

[Credit·Adult·Shoppers의 선택 효과](2026-12-27-reweighting/)에서 한 조건, 두 조건, 세 조건을 만족하는 기존 행을 더 뽑은 결과를 확인했다. [세 표의 집계](2026-12-27-reweighting/summary.csv)와 [기존 Credit의 시나리오별 추출 과정 점검](2026-12-27-reweighting/credit_check.csv)을 구분해 기록했다.

## Credit에서 새 집단을 생성하고 검증한 과정

| 시점 | 무엇을 바꿨나 | 어디에서 확인하나 |
|---|---|---|
| 12월 27일 · 연체 지속성 사후 분석 | 연체, 낮은 사용률, 무납부 횟수의 구성이 같을 때 연체가 이어지는 비율을 비교했다. | [분석과 한계](2026-12-27-credit/persistence/) · [반복별 집계](2026-12-27-credit/persistence/summary.csv) |
| 12월 27일 · 학습표별 가설 | 집단을 하나 가릴 때마다 남은 고객의 집계로 GPT가 다섯 가지 가설을 새로 제안했다. 사전 추천과 평가 후 최고 성능을 구분했다. | [실험 해석](2026-12-27-credit/) · [25개 가설과 비교군](2026-12-27-credit/comparison.csv) · [코드와 모델 입출력](2026-12-27-credit/replay/) |
| 12월 27일 · 집단별 과제 | 4~8월 행동이 가까운 고객을 UMAP에서 묶고 과거에 각 집단에 집중된 행동을 예측 과제로 골랐다. 모든 학습표에 같은 가설을 적용했다. | [실험 결과](2026-12-27-credit-tasks/Credit_Cluster_Tasks.md) · [코드](2026-12-27-credit-tasks/experiment/) · [집계표](2026-12-27-credit-tasks/results/) |
| 12월 27일 · 분할 검증 | 고객 한 명이 정확히 한 번씩 평가에 들어갔는지, 학습용 고객과 겹치지 않는지 확인했다. 생성한 고객의 위치와 실제로 커버한 고객 수를 구분했다. | [분할표](2026-12-27-credit-fixed/verification/Credit_Cluster_Splits.csv) · [반복별 커버리지](2026-12-27-credit-fixed/verification/all_coverage.csv) · [분포 지도](2026-12-27-credit-fixed/reports/Credit_Cluster_UMAP.pdf) |
| 12월 27일 · 고정 가설 | 일곱 가지 특성으로 만든 집단 하나씩을 제외하고, 높은 사용률과 일부 납부가 이어진다는 가설을 동일하게 적용했다. | [설계와 코드](2026-12-27-credit-fixed/) · [결과](2026-12-27-credit-fixed/reports/1227.md) |
| 12월 27일 · 예비 생성 | 군집을 만들지 않고 전체 표에서 세 조건이 동시에 관측되지 않는 경우를 찾아 합성했다. | [조건 탐색과 생성](2026-12-27-combinations/) · [생성 결과](2026-12-27-combinations/result.json) |
| 12월 26일 · 조건별 검증 | 두 가지씩 관측되는 세 조건을 조합한 뒤 실제로 그 조건을 만족하는 고객이 가린 집단에 얼마나 있었는지 확인했다. | [검증 방법](2026-12-26-conditions/) · [조건별 사례](2026-12-26-conditions/Scenario_Cases.csv) · [비교표](2026-12-26-conditions/summary.csv) |

**비교할 때 주의할 점**　일곱 가지 특성으로 군집을 나눈 실험과 월별 행동 특성 15개로 UMAP에서 군집을 나눈 실험은 가려진 고객과 예측 대상이 다르다. 두 실험의 커버리지 차이를 방법의 개선 폭으로 읽을 수 없다. 집단별 과제 실험과 GPT 실험도 비교군에 따라 추가한 행 수가 달라서 각 실험 안의 대조군을 사용한다.

## 이전 모델과 비교 실험

| 질문 | 코드 및 근거 |
|---|---|
| 집단을 가리고 합성하면 해당 고객군 탐색과 채무불이행 예측이 달라지는가? | [실험 설정과 재현](../../sjds_utility/) · [사례별 해설](../../STUDY_GUIDE.md) |
| Adult, Credit, Shoppers에서 집단을 통째로 숨기면 어떤 조건을 제안하는가? | [집단별 검증](../../sjds_cluster/) |
| Adaptive DAG는 기존 합성 방법과 비교해 관측 분포를 얼마나 보존하는가? | [생성기와 설정](../../sjds_dag/) · [모델별 성능표](../../sjds_dag/results/benchmark.csv) |
| DAG와 GPT로 직접 생성한 Credit 데이터는 기존 모델과 얼마나 달랐는가? | [1,000행과 10,000행 비교](../archive/benchmarks/credit_direct.csv) · [실측과 합성 분포](../archive/benchmarks/Credit_RealTrain_DAG_GPT.png) |
| 언어 모델이 직접 생성한 100행의 조건별 빈도는 어떤가? | [직접 생성과 피드백](../../sjds_feedback/) |
| 미관측 조합과 수치 범위 확장을 따로 정의했을 때의 결과는 어떠했는가? | [12월 21일 비교](../../sjds_v4_1221/) · [12월 17일 비교](../../sjds_v3_1217/) · [당시 연구 개요](../archive/previous-overview.md) |

## 이전 발표와 설계 자료

- [집단 가설을 제안하는 연구 설계](../archive/meetings/Scenario_Group_Design.md) · [발표 PDF](../archive/meetings/Scenario_Group_Meeting.pdf) · [편집용 슬라이드](../archive/meetings/Scenario_Group_Meeting.pptx)
- [미관측 조합에 관한 이전 미팅 자료](../archive/meetings/Scenario_Meeting.md) · [발표 PDF](../archive/meetings/Scenario_Overview.pdf)
- [기존 Credit 성능표](../archive/benchmarks/SJDS_Credit_Type1.xlsx) · [초기 UMAP 비교](../archive/benchmarks/SJDS_Type1_UMAP.pdf) · [이전 실험 환경](../archive/benchmarks/requirements-cloud.txt)

과거 자료의 유형 번호는 당시의 정의를 따른다. 현재 연구의 Type 2는 새로운 집단의 생성을 목표로 한다. 한 행의 조건을 충족했는지와 새로운 집단이 나타났는지는 별도로 평가한다.
