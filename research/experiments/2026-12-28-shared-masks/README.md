# 기존 Shared UMAP에서 가린 군집과 합성 행 비교하기

[대표 그림에 가린 군집 겹치기](Overlay_Shared_UMAP.pdf) · [다섯 군집의 위치](Clusters_Shared_UMAP.pdf) · [각 군집을 하나씩 가린 결과](Five_masks_Shared_UMAP.pdf) · [15개 분할 확대본](Per_fold_Shared_UMAP.pdf)

**각 데이터셋의 [대표 Shared UMAP](../2026-12-28-observed/Shared_UMAP.pdf) 좌표와 축 범위를 모든 그림에 그대로 썼다.** Credit에서는 학습 실측 25,271건과 합성 20,000건의 위치를 고정하고 학습에서 제외한 4,729명을 주황색으로 추가했다. 새로 군집을 나누거나 합성 행을 생성하지 않았다.

![기존 Credit 공동 좌표에 가린 실측을 추가한 그림](figures/Credit_overlay.png)

## 원하는 결과 찾기

| 보고 싶은 내용 | Credit | Adult | Shoppers | 세 표 묶음 |
|---|---|---|---|---|
| 원래 두 칸에 가린 실측을 추가 | [그림](figures/Credit_overlay.png) | [그림](figures/Adult_overlay.png) | [그림](figures/Shoppers_overlay.png) | [PDF](Overlay_Shared_UMAP.pdf) |
| 대표 그림의 Type 1과 Type 2를 각각 비교 | [그림](figures/Credit_reference.png) | [그림](figures/Adult_reference.png) | [그림](figures/Shoppers_reference.png) | [PDF](Reference_Shared_UMAP.pdf) |
| 다섯 군집을 색으로 구분 | [그림](figures/Credit_clusters.png) | [그림](figures/Adult_clusters.png) | [그림](figures/Shoppers_clusters.png) | [PDF](Clusters_Shared_UMAP.pdf) |
| 한 군집씩 가린 다섯 번의 결과 | [그림](figures/Credit_folds.png) | [그림](figures/Adult_folds.png) | [그림](figures/Shoppers_folds.png) | [PDF](Five_masks_Shared_UMAP.pdf) |

회색은 학습에 쓴 실측, 주황색은 가린 군집, 파란색은 Type 1, 보라색은 Type 2다. 네 칸 비교의 마지막 칸에서는 **초록색이 Type 2가 도달한 실측**이고 주황색은 놓친 실측이다. 점이 겹치는 곳에서도 비중을 읽을 수 있게 아래 막대에 같은 수치를 표시했다.

## 대표 그림에서 가린 군집을 얼마나 채웠나

원래 대표 그림과 동일하게 유형별 10,000행을 사용했다. 도달률의 분모는 가린 군집 전체다.

| 가린 군집 | 가린 실측 | Type 1 도달 | Type 2 도달 | 두 유형 모두 | Type 2만 |
|---|---:|---:|---:|---:|---:|
| Credit · 대학 학력의 기혼 여성 중심 | 4,729 | 1,470 (31.08%) | 277 (5.86%) | 137 | 140 |
| Adult · 관리직 비중이 높은 기혼 남성 중심 | 8,738 | 971 (11.11%) | 94 (1.08%) | 27 | 67 |
| Shoppers · 주말 재방문 중심 | 1,760 | 66 (3.75%) | 854 (48.52%) | 30 | 824 |

Credit에서 보라색 점이 모인 위쪽 영역은 가린 군집 일부와 겹친다. 가린 실측은 지도 왼쪽과 오른쪽에도 분산된다. Adult도 Type 2가 가린 군집 일부에 접근했지만 전체 도달 수는 Type 1이 많다. Shoppers에서 주말 재방문이 많은 군집을 가렸을 때는 Type 2가 실제 방문 824건에 단독으로 도달했다. [대표 표본별 집계](../2026-12-28-observed/results/examples.csv)

## 다섯 군집을 하나씩 가린 경우

매번 그 군집을 빼고 생성한 별도 표본을 사용했다. [군집별 상세 결과](Per_fold_Shared_UMAP.pdf)는 Credit 1~5쪽, Adult 6~10쪽, Shoppers 11~15쪽이다. 아래 표는 분할별 도달 수를 합산했으며, 한 실측은 한 번만 가렸다.

| 표 | 전체 실측 | Type 1 도달 | Type 2 도달 | Type 2만 도달 |
|---|---:|---:|---:|---:|
| Credit | 30,000 | 10,561 | 1,587 | 804 |
| Adult | 48,842 | 2,441 | 497 | 446 |
| Shoppers | 12,330 | 2,871 | 1,363 | 1,133 |

[15개 분할의 공통 평가 표본](../2026-12-28-observed/results/folds.csv)은 분할마다 유형별 9,000행이다. 대표 그림은 별도로 생성한 Type 1 기준 표본 1만 행과 기존 평가용 Type 2에 시각화용 1천 행을 추가한 표본을 쓴다. **위 두 표의 도달 수는 표본 차이로 달라진다.** 가린 군집에 포함된 [시나리오 해당 실측 674건](../2026-12-28-observed/results/on_same_targets.csv)은 또 다른 평가 대상이다.

![Shoppers의 다섯 군집을 가린 결과](figures/Shoppers_folds.png)

## 같은 좌표인지 확인한 방법

- 기존에 저장한 학습 실측과 두 합성표의 점 좌표를 기준으로 삼았다. UMAP 변환 모델이 저장되지 않아 [원래 입력과 시드](../2026-12-28-verified-scenarios/maps.py)로 모델을 한 번씩 복원했다. 입력 순서와 축 방향까지 되돌려 [저장된 점](../2026-12-28-expansion/embeddings.py)과 원소별 일치를 확인했다. Credit 45,271개, Adult 60,104개, Shoppers 30,570개 모두 좌표 차이가 0이다. [좌표 검산](results/coordinates.csv)
- 원래 학습 실측, 대표 Type 1·2에는 저장한 좌표를 직접 썼다. 같은 입력 벡터가 이미 있으면 추가점에 해당 좌표를 재사용했다. 여러 좌표가 있으면 원래 표시 순서의 첫 좌표를 썼다. 처음 보는 벡터만 기존 모델의 transform으로 투영하고 모든 분할에서 같은 행의 좌표를 공유했다. [기존 축 범위](results/axes.csv) 밖으로 나간 행은 없다.
- 이전 다섯 군집 그림은 군집을 나눴던 실측 전용 좌표로 그렸다. 이번 그림은 [기존 군집 배정](../2026-12-28-common/common_split.py)을 유지한 채 대표 Shared UMAP에서 위치를 표시한다. Credit의 그림은 9월 정보까지 포함한 23개 변수, 군집과 거리 판정은 4~8월 정보와 정적 특성 20개를 쓴다. Adult와 Shoppers는 각각 12개, 16개 변수를 쓴다. 적합 표본과 거리 계산이 달라 기존 군집이 한 영역에 모일 필요는 없다.
- 대표 지도는 학습 실측과 해당 분할의 합성 행까지 포함해 적합했다. 다른 분할에서 가린 실제 행 일부는 이 시각화 기준에 포함돼 있다. 생성기는 매번 그 분할의 네 군집만 학습했고, 지도는 생성 후 비교에만 썼다. 지도에서 겹쳐 보이는 정도로 복원 성공을 판정하지 않는다.
- [이전 거리 판정](../2026-12-28-expansion/reach.py)을 유지했다. 가린 실측에서 군집 안의 다섯 번째 실제 이웃까지 거리 이내에 합성 행이 있고, 그 합성 행의 최근접 실측 15건 중 8건 이상이 가린 군집에 속해야 도달로 집계했다. 기존 실험과 검증 보류분의 처리도 같다.

## 재현

이 폴더에서 `python verify.py`로 공개된 표, 좌표 검산 기록, 그림의 수량과 형식을 확인한다. 좌표를 원본과 직접 대조하려면 [직전 실험의 실행 환경과 비공개 캐시](../2026-12-28-observed/reproduce.md)가 필요하다. 같은 환경 변수를 지정하고 NEXT를 그 실험의 완료된 작업 폴더로 설정한 뒤 `bash run.sh`를 실행한다. [좌표 복원](project.py), [축 확인](bounds.py), [실제 도달 수 검산](check_hits.py), [그림 출력](draw.py) 순으로 진행한다. 외부 API 호출은 없다.
