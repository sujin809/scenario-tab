# 군집별 과제 설정과 결과

[실험 해석](Credit_Cluster_Tasks.md) · [분포 지도와 결과](Credit_Cluster_Tasks.pdf) · [한글 비교표](Credit_Cluster_Tasks.xlsx)

[results](results/)에는 집계값과 생성 설정만 넣었다. 개인별 행과 원자료는 포함하지 않았다.

## 실험 재현

scenario-tab의 커밋 9fc35cb40af9b86e1d6ba0d0fb017629f1e2eec7, UCI Default of Credit Card Clients 원본 엑셀, Python 3.12, 리눅스 환경을 사용했다. 보고서는 Noto Sans CJK가 필요하다.

    cd experiment
    python -m pip install -r requirements.txt
    R=/path/to/scenario-tab D=/path/to/default.xls bash run.sh

생성과 평가는 유료 모델을 호출하지 않는다. 실행 폴더에 개인별 파일이 생긴다. 원본과 합성 행은 연구 환경에 보관해야 한다. 정적 한국어 설명과 위치명은 이번 지도에 맞췄으므로 새 환경에서 동작이 달라지면 군집 대응과 설명을 먼저 검토한다. run.sh는 실험 CSV와 그림 및 PDF를 재생성한다. 엑셀과 마크다운은 이번 실행을 정리한 별도 문서다.

## 집계 데이터 읽기

행정상 내부 군집 번호 0, 1, 2, 3, 4는 각각 이번 지도의 가운데, 아래쪽, 오른쪽, 위쪽, 왼쪽이다. carry는 전액 납부 후 이월·연체, limit는 한도 도달, rebill은 양수 청구로 전환, late는 이월 후 연체, cure는 연체 표시 해소다. primary는 주 과제, candidate는 별도 후보까지 포함한다. events.csv에서 eligible이 0이면 test_conditional은 결측으로 취급한다. hits.csv는 3개 모델 확률을 평균한 뒤 순위를 정한 결과이며 runs.csv는 개별 실행이다. type1_all과 type2_all은 예산을 맞추지 않고 각 유형에서 자격에 맞는 행을 모두 사용했다. near와 elsewhere는 사후 비교다. limit_breakdown과 rebill_check는 결과 확인 뒤 추가한 진단이다.
