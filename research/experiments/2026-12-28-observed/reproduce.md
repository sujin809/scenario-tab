# 재현과 검산

## 공개 결과만 검산할 때

Python 3.12와 [실행 환경](versions.txt)의 numpy, pandas, openpyxl을 사용한다. 이 폴더에서 `python verify.py`를 실행하면 실측 행이나 API 키 없이 검산할 수 있다. `python book_id.py`는 저장된 집계로 엑셀을 만들고 `python coverage_plot.py`는 저밀도 비교 그림을 만든다.

## 원본과 이전 실험 입력이 있을 때

[이전 실행 환경](../2026-12-28-expansion/reproduce.md)의 LLMROOT, BENCHROOT, W, S0, S, PRIOR_RUN을 지정한다. BENCHROOT는 벤치마크 sjds_v3 디렉터리가 들어 있는 경로다. FROZEN에는 직전 분포 확장 실험의 RUN을, NEXT에는 저장소 밖의 새 작업 경로를 절대 경로로 지정한다. OLD_MAPS를 지정하면 이전 [군집별 투영](../2026-12-28-masked-umap/) 좌표를 직접 읽는다. 없으면 같은 환경에서 이전 투영도 다시 만든다. 입력 파일은 신뢰할 수 있는 로컬 캐시를 사용한다. 글꼴은 Noto Sans CJK JP를 썼다.

이 폴더에서 `bash run.sh`를 실행한다. [실행 순서](run.sh)는 입력 의존성을 반영한다. 이번 실행은 개별 학습표의 생성이 끝나는 대로 독립 작업을 병렬로 진행했다. 저장소에는 합성 행, 원본 행, 행별 예측과 좌표를 포함하지 않는다. 전체 재실행은 공개 결과 파일을 갱신한다.

1. [학습표 추출](prepare.sh)과 [통계 작성](candidates.py)은 평가 표본을 제외한다. [저장한 응답](plans/)을 사용한다. [유료 호출 코드](acquire.py)는 실험 이력이며 재현 명령에서 실행하지 않는다.
2. [시나리오 해석](specification_id.py)과 [벤치마크 생성](bench.py), [가린 군집 실험의 생성](generate_id.py)에 같은 집단 정의를 사용한다. [배정 점검](report_id.py)에서 벤치마크와 모든 후보 및 참조 표본의 비중을 확인한다. 집계표의 checked는 배정량을 확인한 행 수다. 하위 표본을 합산하지 않는다.
3. [기존 Type 2 확인](frozen.py) 후 [평가](evaluate_id.py)에서 이전 코드의 입출력 경로와 Type 1 평가 기준 표본을 바꾼다. 실제 행과 생성 후보는 분리된 작업 폴더에 저장한다. [이전 기준 고정](fixed_comparison.py)은 별도 프로세스에서 이전 평가용 Type 1을 읽는다. [같은 조건의 비교](matched_groups.py)는 새 표본과 기존 표본을 둘 다 읽는다.
4. [공유 좌표](maps_id.py), [군집별 좌표와 도달](masks_id.py), [그림](pictures.py)을 만든다. 군집을 정했던 실제 좌표와 Type 2 투영은 원래와 같은지 검사한다. 함께 적합한 지도는 새 Type 1 때문에 모든 점의 위치가 바뀔 수 있다.

## 결과표의 열

- [학습표별 제안](results/scenario_profiles.csv)의 table은 원응답 파일명이다. bench는 기존 벤치마크, 마지막 숫자 0은 군집 하나를 가린 자체 제안, 양수는 해당 조합도 추가로 가린 지정 복원이다. group과 condition은 평가용 설명으로 나중에 결합했다. pair와 returned는 각각 선택 문장에 대응시킨 두 사건의 번호와 모델이 기입한 번호다. 0으로 시작할 수 있어 문자열로 읽는다.
- [관측 시나리오별 실측과 합성](results/scenario_groups.csv)의 두 비중은 같은 학습표에서 합이 각각 1이다. other_abs_gap은 두 조건 열을 제외한 사전 내 사건들의 비율 오차 절댓값 평균이다. 학습표 단위는 네 집단의 학습 비중으로 가중한다.
- [공통 대상 비교](results/on_same_targets.csv)는 최초 미도달 여부를 따지지 않는다. [고정 기준 비교](results/fixed_comparison.csv)는 이전 1만 행이 놓친 저밀도 실측만 사용한다. [조합별 빈도](results/margins.csv)는 각 조건이 몇 행에 함께 나타났는지 세므로 이웃 반경을 쓰는 도달 수와 다르다.
- [평가 기준](../2026-12-28-expansion/protocol.md)과 [기존 열 정의](../2026-12-28-expansion/reproduce.md)를 따른다. ordinary와 tail은 새 관측 시나리오로 생성한 일반 및 저밀도 우선 Type 1이다. plain과 scenario는 기존 밀도 선택 전후의 같은 Type 2다. 생성 시 선택률은 [기존 기준](results/selection.csv), 평가 시 저밀도 비율은 [새 기준](results/density.csv)이다.
- [전체 군집 비교](results/folds.csv)는 유형별 9천 행을 쓴다. matched는 제안한 조건을 만족한 실측, matched_reached는 해당 명세로 생성한 행이 도달한 수다. [대표 그림의 수치](results/examples.csv)는 각 1만 행으로 따로 계산했다.

## 두 합성표의 일치 확인

위에서 지정한 NEXT에 합성표가 남아 있으면 이 폴더에서 `python row_overlap.py`로 [분할별 결과](results/row_overlap.csv)를 다시 계산한다. 각 과제의 세 회차를 유형별로 합친 후 같은 학습표를 사용한 두 표본끼리 비교한다. 대표 그림은 [그림에 쓴 표본 구성](../2026-12-28-shared-masks/project.py)을 따른다. 행 번호를 제외하고 예측 대상까지 모든 열의 값을 반올림 없이 비교한다. common_distinct는 양쪽에 있는 서로 다른 행 수다. type1_matching_rows와 type2_matching_rows는 상대 표본에 같은 값이 하나라도 있는 행을 각 표의 반복 횟수대로 센다.
