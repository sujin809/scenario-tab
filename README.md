# SJDS

**시나리오 기반 정형 데이터 합성 · Scenario-Guided Joint Distribution Synthesis**

기존 표에서 관측한 변수 간 관계를 바탕으로, 아직 관측되지 않은 상황을 제안하고 그에 해당하는 데이터를 만들 수 있을까요?

> **Type 2를 군집당 9만 행 생성한 결과**　실측과 다섯 번의 합성 결과를 데이터셋별로 한 지도에 배치했습니다. 실제 군집을 바꿔 가려도 좌표와 축이 같습니다. [그림과 실험 설정](research/experiments/2026-12-29-coherence/scale.md) · [Joint UMAP 3쪽](research/experiments/2026-12-29-coherence/Joint_UMAP_90000.pdf) · [군집별 상세 15쪽](research/experiments/2026-12-29-coherence/Joint_UMAP_by_group.pdf)

> **공유 UMAP에서 한 군집씩 가린 결과**　같은 지도에서 다섯 군집을 하나씩 제외하고 남은 실측으로 다시 생성했습니다. 전체 좌표를 고정해 가린 실측과 Type 2의 위치를 비교했습니다. [결과와 한계](research/experiments/2026-12-29-joint-mask/) · [전체 지도](research/experiments/2026-12-29-joint-mask/Type2_UMAP.pdf) · [군집별 전체 지도 15쪽](research/experiments/2026-12-29-joint-mask/Type2_by_group.pdf)

> **새 비교 실험**　Type 1을 고정하고 Type 2의 3만 행 중 절반에 새 시나리오를 적용했습니다. Type 2만 복원한 실측은 2,326건에서 3,452건으로 늘었습니다. 추가한 시나리오의 조건까지 맞으면서 이전 두 방식이 놓친 실측은 33건이었습니다. [실험과 한계](research/experiments/2026-12-29-diverse/) · [Joint UMAP](research/experiments/2026-12-29-diverse/Joint_UMAP.pdf) · [군집별 UMAP](research/experiments/2026-12-29-diverse/Clustering_UMAP.pdf) · [시나리오 변경 전후](research/experiments/2026-12-29-diverse/Compare_clusters.pdf) · [Type 1도 가린 군집과 겹치는 이유](research/experiments/2026-12-29-diverse/type1.md)

> **실험 1·2·3 기준**　LLM이 각 학습표에서 관측 가능한 시나리오를 제안하고 Adaptive DAG가 Type 1을 생성합니다. Type 2는 기존 시나리오와 생성 행을 유지했습니다. [학습표별 시나리오](research/experiments/2026-12-28-observed/results/scenario_profiles.csv) · [실험 1·2·3 결과](research/experiments/2026-12-28-observed/) · [결과표 다운로드](research/experiments/2026-12-28-observed/Results.xlsx)

<p align="center">
  <img src="research/experiments/2026-12-28-observed/figures/Credit.png" alt="Credit 공유 UMAP. 왼쪽은 실제 학습표, 오른쪽은 Type 1과 Type 2를 각각 1만 행씩 생성한 결과" width="95%" />
</p>

<p align="center"><em>Credit의 학습표와 합성표를 같은 좌표에서 비교했습니다. 오른쪽의 파란 점은 관측 시나리오를 재현한 Type 1, 보라색 점은 학습표에 없던 상황을 제안한 Type 2입니다.</em> · <a href="research/experiments/2026-12-28-observed/Shared_UMAP.pdf">공유 UMAP PDF</a></p>

<p align="center">
  <img src="research/experiments/2026-12-28-shared-masks/figures/Credit_overlay.png" alt="바로 위 Credit Shared UMAP에 학습에서 가렸던 4,729명의 위치를 주황색으로 추가한 그림" width="95%" />
</p>

<p align="center"><em>바로 위 그림과 좌표와 축이 같습니다. 주황색은 가린 고객, 회색은 학습에 사용한 고객입니다. Type 2가 도달한 277명 중 140명은 Type 1이 놓친 고객이었습니다.</em></p>

[같은 좌표에 가린 군집 겹치기](research/experiments/2026-12-28-shared-masks/Overlay_Shared_UMAP.pdf) · [다섯 군집 위치](research/experiments/2026-12-28-shared-masks/Clusters_Shared_UMAP.pdf) · [실제 도달 여부](research/experiments/2026-12-28-shared-masks/Reference_Shared_UMAP.pdf) · [Type 2만 도달한 실측을 표시한 다섯 군집 비교](research/experiments/2026-12-29-volume/Only_Type2_shared.pdf)

**[군집을 나눈 좌표에서 생성량 비교](research/experiments/2026-12-29-volume/)** · [주말 재방문 예시](research/experiments/2026-12-29-volume/figures/Shoppers_weekend.png) · [15개 군집별 확대 비교](research/experiments/2026-12-29-volume/Cluster_zoom.pdf)

<details>
<summary>군집 구성 변수와 전체 공통 변수로 각각 적합한 이전 그림</summary>

[전체 실측을 회색으로 표시](research/experiments/2026-12-28-observed/All_real_UMAP.pdf) · [가린 군집을 주황색으로 표시](research/experiments/2026-12-28-observed/Masked_real_UMAP.pdf) · [군집을 나눈 실측 전용 좌표](research/experiments/2026-12-28-observed/Five_masks_UMAP.pdf)

</details>

<details>
<summary><strong>Adult</strong> · 공유 UMAP과 가린 군집 비교 보기</summary>

<p align="center">
  <img src="research/experiments/2026-12-28-observed/figures/Adult.png" alt="Adult 학습표와 Type 1 및 Type 2 합성표를 같은 좌표에서 비교한 UMAP" width="95%" />
</p>

<p align="center">
  <img src="research/experiments/2026-12-28-shared-masks/figures/Adult_overlay.png" alt="Adult Shared UMAP과 같은 좌표에 가린 군집을 주황색으로 표시한 그림" width="95%" />
</p>

</details>

<details>
<summary><strong>Shoppers</strong> · 공유 UMAP과 가린 군집 비교 보기</summary>

<p align="center">
  <img src="research/experiments/2026-12-28-observed/figures/Shoppers.png" alt="Shoppers 학습표와 Type 1 및 Type 2 합성표를 같은 좌표에서 비교한 UMAP" width="95%" />
</p>

<p align="center">
  <img src="research/experiments/2026-12-28-shared-masks/figures/Shoppers_overlay.png" alt="Shoppers Shared UMAP과 같은 좌표에 가린 군집을 주황색으로 표시한 그림" width="95%" />
</p>

</details>

<details>
<summary><strong>Type 1 좌표를 고정한 UMAP</strong> · 세 데이터셋 비교 보기</summary>

각 데이터셋의 Type 1 합성 행에만 UMAP을 적합했습니다. 왼쪽은 가린 실측, 오른쪽은 Type 2를 그 좌표에 투영한 결과입니다.

<p align="center">
  <img src="research/experiments/2026-12-28-observed/figures/Credit_fixed.png" alt="Credit Type 1 좌표에 투영한 가린 실측과 Type 2의 위치 비교" width="95%" />
</p>

<p align="center">
  <img src="research/experiments/2026-12-28-observed/figures/Adult_fixed.png" alt="Adult Type 1 좌표에 투영한 가린 실측과 Type 2의 위치 비교" width="95%" />
</p>

<p align="center">
  <img src="research/experiments/2026-12-28-observed/figures/Shoppers_fixed.png" alt="Shoppers Type 1 좌표에 투영한 가린 실측과 Type 2의 위치 비교" width="95%" />
</p>

</details>

---

**SJDS**는 대규모 언어 모델(LLM)이 학습표에서 관측되지 않은 상황을 제안하고, Adaptive DAG가 그 상황에 맞는 행을 생성하는 연구입니다.

[연구 설계](research/METHOD.md) · [실험 보고서](research/experiments/2026-12-28-observed/) · [결과표 다운로드](research/experiments/2026-12-28-observed/Results.xlsx) · [실험 기록](research/experiments/README.md)

## 개요

신용카드 기록에서 5월에 카드를 쓰지 않은 고객, 6월에 청구액이 발생한 고객, 8월에 대금을 이월한 고객은 각각 관찰할 수 있습니다. 세 조건을 동시에 만족한 고객이 학습표에 한 명도 없다면, 남은 기록만으로 이들의 납부 행동을 얼마나 복원할 수 있을까요?

SJDS는 이런 집단이 어떤 상황에서 나타나고 어떤 행동을 공유할지에 관한 가설을 **시나리오**로 정의합니다.

1. **데이터 프로파일링** — 변수의 의미와 분포, 함께 나타나는 값, 지켜야 할 제약을 파악합니다.
2. **시나리오 제안** — 두 유형 모두 LLM이 변수 설명과 학습 집계를 바탕으로 후보 시나리오를 제안하고 선택합니다. Type 1은 관측한 두 사건의 조합을, Type 2는 학습표에서 빠진 상황과 예상 행동을 제안합니다.
3. **통계적 명세화** — Type 1은 조건별 관측 수와 생성 비율을 정합니다. Type 2는 집단을 식별할 조건, 생성에 반영할 관계, 검증할 추가 행동을 정합니다.
4. **Adaptive DAG 생성** — Type 1은 선택한 시나리오에서 관측된 관계와 개인차를 보존합니다. Type 2는 일부 조건을 공유하는 집단에서 분포를 추정하고 주요 행동 조합별 빈도를 유지하며 기존 기준 표본에서 드문 행을 우선 선택합니다.
5. **생성 후 검증** — 각 시나리오의 조건과 집단 내 관계를 확인합니다. Type 2에서는 학습 행 복제 여부와 예측한 추가 행동의 일관성도 검사합니다.

### 시나리오에서 합성 행까지

![Shoppers에서 방문 월과 방문자 유형, 상품 페이지 수를 지정하고 주말 여부와 상품 열람 시간, 종료율을 생성한 사례](assets/scenario-dag/compact/Shoppers.png)

**3월에 처음 방문해 상품 페이지를 하나만 본 이용자**를 예로 들었습니다. 보라색으로 표시한 세 조건을 동시에 만족한 방문은 학습표에 없었습니다. 이 조건으로 합성한 4,500행에서는 주말 여부, 상품 열람 시간, 종료율이 달라졌습니다. 그림은 조건에 맞는 행을 생성하는 과정을 보여 줍니다. 이 사례의 행동 가설은 근거가 부족해 검증을 보류했습니다.

[그래프만 보기](assets/scenario-dag/compact/graph/Scenario_DAG.pdf) · [합성 예시와 함께 보기](assets/scenario-dag/compact/Scenario_DAG.pdf) · [세 데이터셋의 DAG 예시와 생성 근거](assets/scenario-dag/) · [Type 1과 Type 2의 조건 비교](assets/scenario-dag/Comparison.png) · [그림 모음 PDF](assets/scenario-dag/Scenario_DAG.pdf)

## 시나리오 유형

| 유형 | 생성 목표 | 평가 질문 |
|---|---|---|
| **Type 1** | LLM이 학습표에서 관측되거나 학습 분포 안에서 근거가 있는 상황을 선택하고 Adaptive DAG가 그 집단을 재현합니다. | 시나리오별 행동 관계와 전체 표의 분포가 유지되는가? |
| **Type 2** | 시나리오에 따라 학습표에서 관측하지 못한 집단을 생성합니다. | Type 1이 놓친 실제 사례를 포괄하고 예상한 행동까지 재현하는가? |

[수식적 정의](research/SCENARIO_TYPES.md) · [시나리오 명세 양식](research/SCENARIO_TEMPLATE.md) · [명세별 검증 근거](research/experiments/2026-12-28-observed/results/verification.csv)

## 실험과 주요 결과

Credit, Adult, Shoppers의 기존 벤치마크로 분포 재현 성능을 평가했습니다. **실험 2와 3**에서는 UMAP과 KMeans로 각 데이터셋을 다섯 군집으로 나눈 뒤 한 군집씩 가렸습니다. 시나리오 제안에는 나머지 네 군집의 정보만 사용했습니다. 실측과 합성 행이 얼마나 가까운지는 UMAP에 투영하기 전의 변수로 측정했습니다.

### 1. 기존 분포 재현

**Ours**는 LLM이 선택한 관측 시나리오에 따라 Adaptive DAG로 1만 행을 생성했습니다. 같은 평가 분할에서 기록한 CTGAN, TVAE, TabDDPM과 비교했을 때 12개 항목 중 11개에서 가장 좋은 점수를 얻었습니다. Credit의 F1은 TVAE가 0.4597로 더 높았습니다.

| 데이터 | Pairwise TVD ↓ | C2ST (0.5에 가까울수록 좋음) | AUC ↑ | F1 ↑ | 학습 행과 전 열 일치 |
|---|---:|---:|---:|---:|---:|
| Credit | 0.0514 | 0.6650 | 0.7683 | 0.4451 | 0.09% |
| Adult | 0.0260 | 0.5495 | 0.8938 | 0.6298 | 18.43% |
| Shoppers | 0.0455 | 0.5999 | 0.8751 | 0.6305 | 1.01% |

전체 실험의 57개 학습표마다 LLM이 관측한 두 사건으로 집단을 설명하는 방법을 두 가지 제안하고 하나를 골랐습니다. 선택한 두 사건의 해당 여부로 표를 네 집단으로 나누고 학습 비중을 따랐습니다. 38개 응답에서 문장과 사건 번호가 달라 [사람이 작성한 규칙](research/experiments/2026-12-28-observed/specification_id.py)으로 문장을 학습표의 사건에 연결했습니다. [네 집단별 학습 행과 합성 행](research/experiments/2026-12-28-observed/results/scenario_groups.csv)

<details>
<summary>세 데이터셋의 실제 평가 행과 Type 1 합성 행 비교 보기</summary>

<p align="center">
  <img src="research/experiments/2026-12-28-observed/figures/Type1.png" alt="기존 벤치마크에서 Credit, Adult, Shoppers의 실제 평가 행과 Adaptive DAG 합성 행을 비교한 UMAP" width="95%" />
</p>

</details>

[방법별 전체 성능표](research/experiments/2026-12-28-observed/results/benchmark.csv) · [군집을 가린 별도 평가](research/experiments/2026-12-28-observed/results/benchmark_folds.csv)

### 2. 학습표에 없던 집단 생성

가린 군집을 모른 채 제안한 33개 조건 중 14개가 실제로 존재했습니다. 해당 실측 674건 중 **새 Type 1은 33건, Type 2는 595건**에 도달했습니다. 유형별 생성량은 9천 행입니다. 같은 실측에서 이전 Type 1은 309건에 도달했습니다. Type 2는 그대로이고, Shoppers에서 새 Type 1이 학습표에서 빠진 주말 재방문 조합을 생성하는 빈도가 크게 낮아졌습니다.

[같은 실측에서 비교](research/experiments/2026-12-28-observed/results/on_same_targets.csv) · [조건 조합별 빈도](research/experiments/2026-12-28-observed/results/margins.csv)

다음은 새 Type 1을 먼저 1만 행 생성한 뒤, 각 방식으로 9천 행을 더했을 때 처음 놓친 **저밀도 실측** 중 몇 건에 도달했는지 비교한 결과입니다.

| 평가 과제 | 일반 Type 1 | 저밀도 우선 Type 1 | 밀도 선택 전 시나리오 | Type 2 |
|---|---:|---:|---:|---:|
| 가린 군집의 정보 없이 시나리오를 제안한 경우 | 13 / 382 | 26 / 382 | 371 / 382 | 367 / 382 |
| 실제 조합을 알려 주고 해당 행을 모두 제거한 경우 | 185 / 593 | 212 / 593 | 557 / 593 | 565 / 593 |

자체 제안의 382건 중 375건은 Shoppers였습니다. 가린 실측에서 확인한 14개 조건 모두 별도 Type 1 9만 행에서도 나타났습니다. Type 2는 특정 상황에 더 집중할 수 있었지만, **새로운 행동 관계를 만들었다는 근거는 부족합니다.**

[데이터셋별 결과](research/experiments/2026-12-28-observed/results/summary.csv) · [저밀도 선택 전후 비교](research/experiments/2026-12-28-observed/figures/coverage.png) · [거리와 평가 기준](research/experiments/2026-12-28-expansion/protocol.md)

#### 가린 군집 전체에는 얼마나 도달했을까요?

제안 조건에 관계없이 가린 실측 전체를 살펴봤습니다. 각각 9천 행을 생성했을 때 **15개 군집 중 14개에서 Type 1이 놓친 실측 일부에 Type 2가 도달했습니다.** 군집 전체의 도달 수는 2개에서 Type 2가 더 많았고 12개에서 Type 1이 더 많았습니다. 나머지 한 군집은 두 방식 모두 0건이었습니다.

[기존 분할별 집계](research/experiments/2026-12-28-observed/results/folds.csv) · [대표 Shared UMAP에서 Type 2만 도달한 실측 보기](research/experiments/2026-12-29-volume/Only_Type2_shared.pdf) · [대표 좌표 검산](research/experiments/2026-12-28-shared-masks/)

#### 생성량을 늘리면 Type 1이 놓친 사례에 더 도달할까요?

시나리오를 고정하고 유형별 생성량을 9천 행에서 3만 행으로 늘렸습니다. 다섯 군집을 한 번씩 가린 결과를 합산했습니다.

| 데이터셋 | Type 2가 도달한 실측 비율 | 두 유형을 함께 늘릴 때 Type 2만 도달한 수 | Type 1은 9천 행으로 유지할 때 Type 2만 도달한 수 |
|---|---:|---:|---:|
| Credit | 5.29% → 7.64% | 804 → 450 | 804 → 1,202 |
| Adult | 1.02% → 1.53% | 446 → 547 | 446 → 672 |
| Shoppers | 11.05% → 16.02% | 1,133 → 1,329 | 1,133 → 1,587 |

아래 그림은 **군집을 나눴던 UMAP**에 유형별 3만 행을 겹쳤습니다. 각 줄은 한 군집을 가린 결과입니다. 마지막 열에는 전체 실제 행을 회색으로 깔고 **Type 1이 놓치고 Type 2만 도달한 실제 행**을 초록색으로 표시했습니다. Shoppers의 주말 재방문 중심 군집에서는 1,760건 중 885건이 이에 해당했습니다. 이 예시는 결과를 확인한 뒤 선택했습니다.

[유형별 9천 행](research/experiments/2026-12-29-volume/Only_Type2_9000.pdf) · [유형별 3만 행](research/experiments/2026-12-29-volume/Only_Type2_30000.pdf) · [같은 배율로 비교한 15쪽](research/experiments/2026-12-29-volume/Cluster_zoom.pdf) · [평가 방법과 총 생성량을 맞춘 비교](research/experiments/2026-12-29-volume/)

<details>
<summary><strong>Credit</strong> · 다섯 군집을 하나씩 가린 결과</summary>

<p align="center">
  <img src="research/experiments/2026-12-29-volume/figures/Credit_30000.png" alt="Credit에서 한 군집씩 가리고 Type 1과 Type 2의 분포와 실측 도달 결과를 비교한 그림" width="100%" />
</p>

</details>

<details>
<summary><strong>Adult</strong> · 다섯 군집을 하나씩 가린 결과</summary>

<p align="center">
  <img src="research/experiments/2026-12-29-volume/figures/Adult_30000.png" alt="Adult에서 한 군집씩 가리고 Type 1과 Type 2의 분포와 실측 도달 결과를 비교한 그림" width="100%" />
</p>

</details>

<details>
<summary><strong>Shoppers</strong> · 다섯 군집을 하나씩 가린 결과</summary>

<p align="center">
  <img src="research/experiments/2026-12-29-volume/figures/Shoppers_30000.png" alt="Shoppers에서 한 군집씩 가리고 Type 1과 Type 2의 분포와 실측 도달 결과를 비교한 그림" width="100%" />
</p>

</details>

### 3. 집단별 예측 효용

가린 군집마다 필요한 예측 과제를 정하고 예측 점수 상위 100건에 실제 대상이 몇 건 포함됐는지 비교했습니다. 예를 들어 Credit에서는 8월 청구액이 한도보다 적었던 고객 중 9월에 한도에 도달할 고객을 예측했습니다.

자체 제안으로 비교할 수 있었던 13개 과제에서 일반 Type 1과 Type 2를 각각 같은 수만큼 추가했습니다. 평균 적중 수는 실측만 60.38건, Type 1 추가 60.15건, Type 2 추가 61.00건이었습니다. Type 2의 적중 수는 Type 1보다 **5개 과제에서 늘고, 7개에서 같았으며, 1개에서 줄었습니다.** 모든 과제에서 차이의 95% 구간이 0을 포함했습니다.

[집단별 예측 결과](research/experiments/2026-12-28-observed/results/outer.csv) · [학습 구성별 비교](research/experiments/2026-12-28-observed/results/outer_summary.csv)

## 저장소 구조

```text
scenario-tab/
├── sjds/                         # 데이터 읽기와 변수 처리
├── sjds_dag/                     # Adaptive DAG 생성기
├── sjds_cluster/                 # 군집 가리기와 변수 의존 관계
├── sjds_utility/                 # 집단별 예측 평가
└── research/
    ├── METHOD.md                 # 연구 방법과 구현 범위
    ├── SCENARIO_TYPES.md         # Type 1과 Type 2의 정의
    ├── UPDATES.md                # 연구 결정과 변경 이유
    └── experiments/
        └── 2026-12-28-observed/ # 현재 기준 실험
            ├── figures/          # UMAP과 비교 그림
            ├── results/          # 과제별 집계표
            ├── verify.py         # 공개 결과 검산
            └── run.sh            # 전체 실험 재실행
```

## 설치 및 실행

저장소에 공개된 수치와 그림을 검산하려면 Python 3.12 환경에서 다음 명령을 실행합니다. 원본 데이터나 API 키는 필요하지 않습니다.

```bash
git clone https://github.com/sujin809/scenario-tab.git
cd scenario-tab
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 pandas==2.2.3 openpyxl==3.1.5
python research/experiments/2026-12-28-observed/verify.py
```

생성부터 재실행할 때는 원본 데이터와 이전 분할별 캐시가 필요합니다. 저장한 LLM 응답을 재사용하므로 추가 호출은 없습니다. 개별 실측 행, 합성 행과 예측 점수는 저장소에 포함하지 않습니다.

[전체 실험 재현 방법](research/experiments/2026-12-28-observed/reproduce.md) · [실행 환경](research/experiments/2026-12-28-observed/versions.txt) · [연구 변경 이력](research/UPDATES.md) · [이전 실험 안내](https://github.com/sujin809/scenario-tab/blob/1f6f440717ff2c61d46f6ae3d2cbc109ab19010d/README.md)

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
