# Credit 1227 집단 가림 실험

[결과 해석](reports/1227.md) · [반복별 결과](saved_results/) · [분할 검증](verification/) · [발표 자료](reports/Credit_1227.pptx) · [분포 지도](reports/Credit_Cluster_UMAP.pdf)

이 실험은 시나리오를 한 가지로 고정했다. 이후 실험에서는 [월별 행동으로 군집과 과제를 다시 정하고](../2026-12-27-credit-tasks/), [학습표마다 가설 다섯 개를 제안](../2026-12-27-credit/)했다.

생성기는 당시 scenario-tab 커밋 `9fc35cb`의 구현이다. 이 폴더에서 Python 3.12와 Linux 환경을 사용한다. 저장소 루트의 sjds, sjds_dag, sjds_cluster, sjds_feedback, sjds_v4_1221 모듈이 필요하다. 원본 데이터는 대만 신용카드 고객 30,000명의 UCI 원본 엑셀이다. ID를 포함한 열 이름이 두 번째 줄에 있는 default.xls를 지정한다.

```bash
python -m pip install -r requirements.txt
export R=/absolute/path/to/scenario-tab
export D=/absolute/path/to/default.xls
bash run.sh
```

Noto Sans CJK와 저장소의 SJDS_Cluster_Design.pptx를 사용한다. 그림과 표는 downloads에 생성된다. 코드에서 사용하는 0~4는 군집 배정 배열의 순번일 뿐이다. 명칭은 groups.csv의 고객 특성을 따른다. 시드 1227로 선택한 주 분석은 나이 중앙값 26세, 사용률 중앙값 69%인 집단을 제외한 경우다.

- prepare.py는 평가 전용으로 5개 군집과 학습용 행을 나눈다. k_review.py에서 후보를 비교한다. review_k.md는 평가용 LLM의 지시문이며 saved_results/k_opinion.json은 이번 대화에서 데이터의 진단 지표를 본 뒤 내린 판단이다. 이번 실험의 군집 수는 5로 고정했다.
- scenario.json은 대화에서 제안하고 고정한 가설이다. 새 API 호출을 수행하지 않는다. method.py와 generate.py는 학습표만 받는다. 동일한 후보를 두 방식으로 추출하므로 두 표 사이에 같은 행이 있을 수 있다. 'PAY_6'는 가장 이른 달의 실제 상환 상태다. 이 상태의 빈도표와 학습표 전체의 조건부 빈도표를 결합하고 열마다 내부 검증으로 비중을 조절한다. 사례가 40개 미만이면 학습표 전체를 참조한다.
- evaluate.py와 geometry.py에서만 생성 후 가려 둔 결과를 대조한다. audit/task.csv의 seed=0은 세 모델의 확률을 평균한 결과다. audit/geometry.csv의 coverage는 가린 집단 내 다섯 번째 이웃 기준 커버리지다. precision은 전체 합성 행 중 가린 집단에 배정됐으며 가장 가까운 실제 고객의 이웃 반경 내에 든 비율이다. full23은 주 분석에만 측정했다. compare.py의 신뢰구간은 고정한 모델에 대한 고객 단위 짝지은 부트스트랩이다.
- check.py는 30개 배치의 구조와 합성 고객의 배정 수, 실제 행과의 완전 일치, 20개 예측 결과를 재확인한다. audit/assignment.csv에서 assigned는 합성 행에 평가자가 배정한 군집이다. exact_train과 exact_test는 배치별 완전 일치 건수이며 각 배정 행에 반복되므로 합산하지 않는다.
- map.py는 주 분석의 첫 번째 반복에서 50,000개 점을 함께 투영한다. 평균 커버리지는 그림에서 읽을 필요 없이 7개 특성으로 직접 계산한다. UMAP 좌표는 기기와 환경에 따라 약간 달라질 수 있다.
- 검증한 원래의 집계 결과는 saved_results에 있다. 새 실행은 별도의 audit 폴더에 기록한다. train과 hidden은 원본 행 또는 고객별 예측을 담으므로 공유하지 않는다. 합성표에도 실제 행과 완전히 일치하는 사례가 있으므로 익명성이 보장되지 않는다.
