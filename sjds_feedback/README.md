# SJDS Type 1 조건부 결합분포 피드백

[전체 연구를 사례로 읽기](../STUDY_GUIDE.md) · [발표 및 결과 자료](reports/) · [집계 데이터](results/)

이 폴더는 당시 실험의 기록이다. 원자료와 개별 합성 행은 저장소에서 제외했다. 아래 ZIP 경로는 기존 연구 환경에 해당한다.

Adult 22개, Credit 24개, Shoppers 16개 시나리오 카드에 적용한다. 카드별 배정량은 기존 Type 1과 같으며 데이터셋별 합계는 10,000행이다. Type 2와 3은 발표 자료에 확장 방향만 제시했다.

## 오프라인 실행

기존 비공개 SJDS_cloud_resume의 전체 LLMTab 폴더와 requirements-cloud.txt에 맞춘 Python 환경이 필요하다. 이 코드에는 원본 데이터, 응답 캐시, 인증 정보가 들어 있지 않다. 기존 모듈이 상대 경로를 사용하므로 LLMTab/sjds_v3에서 실행한다. 아래 경로는 현재 클라우드 기준이다.

```bash
cd /workspace/sjds-resume/LLMTab/sjds_v3
scripts=/workspace/scenario-tab/sjds_feedback
../.venv/bin/python "$scripts/check.py"
../.venv/bin/python "$scripts/run.py" --dataset credit --card r1_S11
for dataset in adult credit shoppers
do
    ../.venv/bin/python "$scripts/run.py" --dataset "$dataset" --replay
    ../.venv/bin/python "$scripts/run.py" --dataset "$dataset"
done
```

기본값은 새 API 호출 0회다. `--replay`는 과거 Precision 응답을 재검증해 다음 요청을 계산한다. 기존 응답 37개에서 구형 Credit 응답 12개를 빼고 25개를 읽는다. 채택 행은 Adult 421개, Credit 35개, Shoppers 133개다. 과거 행은 새 실험에 합산하지 않는다.

## 생성 절차

1. 기존 시나리오 조건과 우선순위로 학습 행을 배정한다. 실제 평가 데이터는 목표 추정에 쓰지 않는다.
2. 카드의 DAG에서 부모가 자식보다 먼저 등장하는지 검증한다.
3. Credit은 PAY_2부터 PAY_6까지 연체한 달 수를 0, 1, 2 이상으로 나눠 다음 달 채무불이행 여부와 교차한다. 표본 20건 미만인 구간이 있으면 연체 유무로 합친다. 이 구분도 어려운 경우와 Adult, Shoppers에서는 타깃의 부모 변수를 중앙값 또는 최빈 범주로 이분한 뒤 양쪽이 20건 이상인 후보 중 정규화 상호정보량이 가장 큰 것을 고른다. 적합한 구분이 없으면 카드 전체의 타깃 비율을 쓴다. 20건 기준은 타깃과 교차하기 전 구간에 적용한다.
4. GPT가 타깃을 포함한 모든 값을 생성하도록 학습 집계, DAG, 조건, 조합별 목표를 전달한다. 원본 행을 프롬프트에 넣지 않는다. 첫 표가 주요 목표이고 나머지 표는 같은 배치에 대한 보조 지침이다. 조합별 목표를 강제하지 않으며 실제 채택은 기존 형식, 범위, 시나리오 및 데이터셋별 규칙으로 판단한다.
5. 누적 채택 분포와 학습 분포의 TVD를 기록한다. 누적 채택 수 n, 학습 비중 p, 조합별 채택 수 c에 대해 부족량은 e = np − c다. 배치 크기 b는 Adult 최대 45행, 나머지 최대 34행이다. 양의 부족량 합이 b/4를 넘으면 그 합이 b/4가 되도록 e 전체를 축소한다. 이 25%는 과도한 보정을 줄이기 위한 초기 설정이다. bp에 보정량을 더하고 음수를 0으로 바꾼 뒤 합이 b가 되도록 정규화하고 최대 잔여 방식으로 정수화한다.

## 결과와 재개

기본 저장 위치는 `v4/feedback_runs/{new,replay}/데이터셋/카드/`다. `--output`으로 루트를 바꿀 수 있다.

- `status.json`은 배정량, 채택 수, 조합별 학습 비중, 다음 목표, TVD를 담는다. `next_request.json`은 미완료 카드의 다음 요청이다.
- 새 생성 시 `batch-*.json`에 응답과 요청 해시를 보관한다. 재개할 때 요청이 달라지면 중단한다. 채택 행과 출처는 `accepted.csv`, `trace.csv`에 각각 저장한다.
- 전체 카드를 실행하면 데이터셋별 `summary.csv`가 만들어진다. 모든 카드가 완료되면 10,000행 합본과 추적표를 저장한다.

새 유료 생성은 OpenRouter의 `openai/gpt-4.1-mini`를 사용한다. 비용 승인을 받은 뒤 환경 변수 `OPENROUTER_API_KEY`와 이번 실행의 최대 신규 요청 수 `--calls N`을 함께 지정할 때만 호출한다. 재생 모드와 함께 사용할 수 없다. 같은 출력 루트의 새 실험 세 데이터셋에 대해 저장된 비용이 10달러에 도달하면 다음 호출을 멈춘다. 응답 후 계산하므로 마지막 요청으로 초과할 수 있고 이전 실험 비용은 포함하지 않는다.

## 검증 범위

`check.py`는 네트워크 호출을 막고 62개 카드의 정수 배정, 기존 응답 재생, 잘못된 행의 거부, 저장 후 재개를 검사한다. 발표 자료의 Credit r1_S11 예시는 별도의 과거 DAG + GPT 합성표 첫 100행으로 계산했다. 다음 34행 중 연체 경험자 목표가 3명에서 7명으로 바뀐다. 이 수치는 요청 목표다. 새로운 1만 행 생성과 Pair TVD, C2ST, TSTR AUC 및 F1, 학습 행 일치율 평가는 아직 수행하지 않았다.

## Credit r1_S11 직접 생성 예시

별도 실험으로 이 대화의 AI가 만들어 낸 100행을 34, 34, 32행 순으로 검증한다. 각 배치의 24개 정수는 카드의 DAG 열 순서이며 청구액을 NT 달러 단위로 직접 기록했다. pilot.py는 금액을 두 배열로 무손실 변환한 뒤 기존 검증기를 사용한다. 변수나 타깃을 다시 표본 추출하지 않는다. 비교 가능한 다섯 달의 청구액과 다음 달 납부액, 연령 구간과 신용한도 구간도 보조 표에 포함했다.

비공개 LLMTab/sjds_v3에서 실행한다. 기존 결과 폴더가 있으면 해당 폴더의 보고서가 다시 작성된다. 내려받은 ZIP에서는 assistant_100 폴더의 위치에 맞추어 아래 경로를 수정한다.

```bash
scripts=/workspace/scenario-tab/sjds_feedback
../.venv/bin/python "$scripts/pilot.py" v4/feedback_runs/assistant_100
../.venv/bin/python "$scripts/compare.py" v4/feedback_runs
```

pilot_comparison.csv에서 previous_first100은 이전 DAG+GPT의 r1_S11 합성 929행 중 앞 100행, assistant_direct는 이번 대화에서 직접 만든 100행이다. train은 학습 참조 집단, heldout은 생성 후에만 비교한 동일 카드 평가 집단이다. none, one, multi는 PAY_2~PAY_6의 연체 횟수 0회, 1회, 2회 이상이며 뒤의 0과 1은 다음 달 채무불이행 여부다. late와 positive는 각각 연체 경험자와 다음 달 채무불이행 비중이다. history_label_tvd_train은 이 여섯 조합의 학습 분포 대비 TVD다. bill2_positive_equal은 BILL_AMT2가 양수이고 PAY_AMT1과 같은 행의 비율이다. ending00은 양수 청구액 중 100의 배수 비율이다. exact_train은 전체 학습표와 완전히 일치하는 행의 비율이다.

Pair TVD와 TSTR은 같은 카드에 속하는 실제 평가 534행으로 계산했다. C2ST는 실제 평가에서 고정 시드 1214로 100행을 추출해 각 합성표와 비교했다. 카드 한 개의 소규모 탐색 결과이며 생성 주체도 다르다. 전체 Type 1 성능 또는 피드백만의 효과를 추정할 수 없다. OpenRouter 유료 생성은 실행하지 않았다. 선택 옵션 --pilot-100은 별도 api_100에만 저장하며 기본 유료 호출 수는 0이다.
