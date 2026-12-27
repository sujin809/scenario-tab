# 카드 고객 전체 표에서 미관측 조합 생성하기

군집 분할, 외부 API 호출, 별도 평가표 없이 진행한 예비 점검이다. 탐색 조건과 합성 결과의 요약을 포함한다. 원본 데이터와 행 단위 출력은 포함하지 않았다.

## 실행 순서

당시 생성기 버전은 `9fc35cb`다. 원본 대만 카드 고객 파일을 저장소의 `data/default.xls`에 놓고 루트에서 실행한다. 아래는 세 조건의 결합을 점검한 이전 실험이다. 현재의 [두 가지 생성 목표](../../README.md)와 구분한다.

```bash
export R="$PWD"
export PYTHONPATH="$R:$R/sjds_dag"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python research/experiments/2026-12-27-combinations/unseen.py
python research/experiments/2026-12-27-combinations/demo.py
```

- unseen.py는 쌍별 관측 건수와 미관측 조합 25개를 support.json에 저장한다.
- demo.py는 저장소의 sjds_dag/synthesis.py를 이용한다. sjds_cluster/parents.json에서는 열 간 의존 관계만 읽는다. 군집을 계산하거나 군집 결과를 읽는 단계는 없다.
- result.json은 조건, 두 조건씩 등장한 횟수, 생성기에서 꺼내 검사한 행 수, 통과 행 수, 중복을 제외한 행 수를 담는다. 실행 시 통과한 합성 행을 별도 CSV로 저장한다. 생성기는 내부적으로 더 큰 후보 풀을 만든 뒤 12,000행을 추출해 반환한다.
- age는 나이, limit은 신용 한도다. delays, full, activity는 각각 최근 6개월 중 연체 기록, 전액 납부 기록, 양수 청구액이 있던 개월 수다. util과 paid는 6개월 월별 청구액과 납부액의 중앙값을 각각 신용 한도로 나눈 값이다.
- 나이, 한도, 두 금액 비율은 cuts에 저장된 구간을 0부터 센다. 첫 구간은 양끝을 포함하며 나머지는 하한을 제외하고 상한을 포함한다. 개월 수는 실제 횟수다. pair_support는 조건이 기재된 순서대로 첫째와 둘째, 첫째와 셋째, 둘째와 셋째 조건의 동시 관측 수다.
