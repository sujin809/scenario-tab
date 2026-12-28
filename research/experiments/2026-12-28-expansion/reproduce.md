# 재현과 공개 검산

이 폴더에서 [환경 기록](versions.txt)의 pandas, numpy, openpyxl을 설치한 Python으로 `python verify.py`를 실행하면 원본이나 API 키 없이 집계 간 일치, 표본 수, 그림과 엑셀을 확인할 수 있다. `python summarize.py`와 `python workbook.py`를 차례로 실행하면 명세와 과제별 집계에서 요약표와 엑셀을 다시 만든다.

## 비공개 입력이 있는 환경에서 다시 실행하는 경우

학습 자료, 개인 단위의 실측과 합성 행, 예측 점수, UMAP 좌표는 저장소에 없다. 아래 실험의 신뢰할 수 있는 로컬 캐시와 같은 버전의 Python 환경이 필요하다. 기존 그림과 집계는 재실행 시 갱신된다. 글꼴은 Noto Sans CJK JP를 썼다.

| 환경 변수 | 입력 |
|---|---|
| LLMROOT, BENCHROOT | SJDS 인수인계 폴더와 벤치마크의 sjds_v3가 있는 폴더. 같은 위치면 후자는 생략 가능 |
| W | [공통 군집 실험](../2026-12-28-common/)의 작업 폴더 |
| S0 | [유형별 실험](../2026-12-28-types/)의 input 폴더를 담은 상위 경로. 15개 학습표와 군집 배정, 가린 실측 및 비교용 Type 1 포함 |
| S | [시나리오별 DAG 실험](../2026-12-28-edges/)의 작업 폴더 |
| PRIOR_RUN | [이전 검증 실험](../2026-12-28-verified-scenarios/reproduce.md)의 작업 폴더. a의 조건별 Type 1 3만 행과 b의 분할별 기준 표본을 사용 |
| RUN | 저장소 밖에 새로 만들 작업 폴더의 절대 경로 |

변수를 내보낸 뒤 이 폴더에서 `bash run.sh`로 실행한다. [실행 순서](run.sh)는 의존 순서다. 이번 실행에서는 분할별 생성이 끝나는 대로 후속 분석을 병렬로 진행했다. 이전 가설과 명세를 고정하고 외부 API 호출 없이 재생성한다. 검증 통과 여부는 전체 성적의 분모를 바꾸지 않는다. 실험 1의 비교법 세 개는 [기존 벤치마크](../2026-12-28-common/results/benchmark.csv)에서 읽는다.

## 표 읽는 법

- task는 지정 복원과 자체 제안 실험을 구분한다. dataset, fold는 표와 가린 군집을 연결한다. mask_rank가 0이면 자체 제안한 분할, 양수면 지정한 조합을 추가로 제거한 과제다. rank는 원래 제안 순서다.
- [조건별 판정](results/verification.csv)의 main_matches, extra_matches는 세 번 중 예상 방향이 나온 횟수다. actual_main, actual_extra는 가린 실측에서의 부호 보정 차이다. 양수가 예측과 같은 방향이며 빈칸은 계산 불가다. review는 상황과 단서의 연결에 대한 메모, reason은 최종 보류 근거다.
- [거리 평가](results/regions.csv)의 ordinary, tail, plain, scenario는 차례대로 일반 Type 1, 저밀도 우선 Type 1, 선택 전 시나리오, 최종 Type 2다. low는 저밀도 합성 행의 비율, added는 처음 놓친 실측 중 추가 도달한 수, rare는 그중 저밀도 실측 수다. repeat는 세 번 모두 근처에 합성 행이 있던 실측 수다. 110k는 초기 Type 1을 11만 행으로 늘린 진단이다.
- [저밀도 한정 비교](results/low_only.csv)의 strict는 저밀도 후보만 복원 추출한 대조군, all_sparse는 해당 후보를 빠짐없이 한 번씩 쓴 경우다. unique는 일반과 저밀도 우선 Type 1이 모두 놓쳤지만 Type 2가 도달한 수다. 두 Type 1 표본은 후보를 공유한다.
- [군집별 예측](results/outer.csv)에서 comparable이 거짓인 과제는 요약에서 제외한다. type1_lo, type1_hi는 일반 Type 1 대비 상위 100건의 적중 수 차이에 대한 짝지은 95% 구간이다.
