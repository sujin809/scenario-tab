# 검증 자료

먼저 연구 설계 문서와 고객별 설명이 있는 Scenario_Cases.csv를 읽는다. 조건별 실측 고객은 중복될 수 있어 집단 단위 합산은 한 사람당 한 번만 셌다.

재현은 기존 scenario-tab 저장소의 sjds_cluster와 sjds_dag를 PYTHONPATH에 추가해 sjds_v3에서 실행한다. 첫 번째 인수는 기존 Credit 결과 폴더, 두 번째는 쓸 수 있는 새 빈 폴더, 선택적인 세 번째는 25회 재분할에서 생성한 private 폴더다. 원본 고객 정보 및 개별 합성 행은 포함하지 않았다.

```bash
python /path/to/check_scenarios.py /path/to/cluster/default /path/to/output /path/to/utility/private
```

summary.csv의 fold가 0이면 집단 전체를 가린 다섯 실험이며 나머지는 추가 재분할이다. 추가 재분할의 거리 결과는 비워 두었다. group의 순서는 연구 설계 문서의 다섯 집단 표와 일치한다. per_scenario.csv의 구간 번호는 기존 학습표의 구간 정의를 가리킨다. 실제 조건은 Scenario_Cases.csv를 참고한다.
