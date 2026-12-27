# Credit 군집별 GPT 실험

[실험 요약](../README.md) · [자세한 결과](reports/1227.md) · [엑셀](reports/Credit_GPT_Scenarios.xlsx) · [PDF](reports/Credit_GPT_Scenarios.pdf)

[저장된 제안](plans/)에는 학습표 다섯 개의 집계 프롬프트와 GPT 응답이 있다. 답변 속 설명은 검증되지 않은 가설이며 일부는 전체 비율을 조건부 비율처럼 인용했다. 예를 들어 전액 납부와 이월이 섞인 군집을 가렸을 때 다섯 번째 제안은 전체 변화 중 안정적인 비율 77.79%를 한도 사용률 90% 이상 집단의 값처럼 서술했다. 수치와 문장은 표집에 사용하지 않는다. 세 가지 선택 필드만 적용했다.

## 재현

당시 기본 생성기는 scenario-tab의 `9fc35cb`를 사용했다. 현재 저장소 루트에서 아래와 같이 실행한다. Linux, Python 3.12, Noto Sans CJK 환경에서 UCI Default of Credit Card Clients 원본 엑셀을 사용했다.

    replay=research/experiments/2026-12-27-credit/replay
    python -m pip install -r "$replay/requirements.txt"
    R="$PWD" D="$PWD/data/default.xls" bash "$replay/run.sh"

실험 당시 집계는 [results](results/)에 보존했다. 실행 후 새로 계산한 수치는 `audit/`에 별도로 생성된다. `query_once.py`는 처음 가설을 받은 과정을 기록한 별도 유료 호출 코드이며 `run.sh`에서 호출하지 않는다. 새 제안을 생성하려면 저장된 결과와 섞이지 않도록 별도 실험으로 진행한다.

API에 다시 연결하지 않고 저장된 제안을 재생한다. 새 원본 또는 라이브러리 버전으로 군집이 달라지면 저장된 입력과 일치하지 않아 검사가 중단될 수 있다. 실행 결과는 audit 및 output에 만들어진다. 고정된 캡션, 엑셀, 노션 수정본은 이번 실행 결과를 설명한다. 결과표의 group 열 0~4는 각각 가운데, 아래쪽, 오른쪽, 위쪽, 왼쪽이다. arm 열의 p1~p5는 그 학습표에서 GPT가 제시한 순위다. real은 실측만, repeat는 복원추출, type1은 기존 분포, fixed는 이전의 단일 가설, blend는 다섯 제안의 정규화된 가중치를 평균한 방식이다.

## 비교 기준

각 실험의 5만 후보에서 1만 행을 고른다. 일반 가중치에 16의 s제곱을 곱했다. s는 해당 상태가 관찰된 월 비율, 해당 사용률 구간인 월 비율, 해당 변화가 관찰된 월간 전이 비율을 평균한 값이다. 기존 단일 고사용률 가설은 기존의 연속 변화당 두 배 규칙을 사용한다. 같은 후보와 추출 난수를 공유한다. 겹치는 행이 있으므로 독립 반복이 아니다. 주 분석에서 공통 학습 행 수를 맞추기 위해 가장 적은 과제 적격 합성 행 수를 적용했다. 직전 두 유형 비교와 기준 행 수, 추가 행 선택 순서가 달라 이전 결과와 직접 대조할 수 없다.

results/comparison.csv에 전체 비교가 있다. results/isolate.csv는 조건 충족 행과 동수의 Type 1 추가 비교다. results/coverage.csv에서 strict_cover는 조건을 충족한 합성 행에 가까운 실제 고객 수이며 strict_both는 해당 실제 고객도 같은 조건에 해당한 경우다. 전체 결과를 보고 시나리오를 사후 선택했을 때의 이점과 GPT의 사전 추천 성능은 구분한다. 세 번 반복은 고정된 제안에 관한 결과이며 LLM 자체의 응답 변동은 추정하지 않았다.
