# SJDS v3 코드

**실행 위치:** 모든 명령은 이 `code/` 폴더에서 실행한다. 원래 `sjds_v3` 폴더 구조를 그대로 두었으므로 import도 그대로 동작한다. `python -m v3.<모듈>` 형식으로 실행한다.

## 준비

```bash
python -m pip install -r requirements.txt
export OPENROUTER_API_KEY=...                        # LLM 단계에만 필요. 키는 파일에 저장하지 않는다
export SJDS_SCENARIO_TAB=../../scenario-tab-1215     # Shoppers 메타·원자료, 기존 Type 1 응답 (기본값 ../scenario-tab-1215)
export SJDS_PILOT=../../sjds_archive/pilot/v3        # 보관된 v1·통계 카드 표, benchmark.csv (기본값 ../sjds_archive/pilot/v3)
ln -s <원자료 폴더> data                              # data/adult/adult-all.csv, data/default.xls (저장소에 포함하지 않음)
git clone https://github.com/yandex-research/tab-ddpm.git v2/tab-ddpm
git -C v2/tab-ddpm checkout b476257dd460b778ba09eb97f7a51d6490fa17f8
```

- **데이터셋 이름:** `default`는 Credit(대만 신용카드)이다.
- **LLM:** `openai/gpt-4.1-mini`(OpenRouter), temperature 0.4.

## 단계별 파일

| 단계 | 내용 | 파일 |
|---|---|---|
| a · 프로파일링·분할 | 80/20 분할(`default_rng(0)`). 외삽 축 자동 선택(p90 경계, 8칸). 구간화, NMI. | `v2/setup_data.py`, `sjds/common.py`, `sjds/profile.py`, `sjds/meta/*.json` |
| b · 시나리오 제안 (LLM) | **Type 1** 카드: 기존 응답 `final/*/T1_sources.json`, `v3/cards/`. 게이트: `sjds/scenario.py` | `v3/core.py`(scenarios) |
| | **Type 2** 미관측 조합: 자유 제안 → 쌍 그래프 ID → family → conditional | `online.py`, `v3/discover.py`, `pairs.py`, `propose.py`, `families.py`, `conditional.py`, `anchors.py` |
| | **Type 3** 외삽 방향 | `v3/discover.py`, `v3/extend.py` |
| | Shoppers Type 2·3 (쌍 ≥20, 자동 축) | `v3/shop_llm.py`, `v3/shop_core.py` |
| c · 조건부 생성 | Type 1: 집단 내부 NMI 순서(w=n/(n+500)) + 순차 CART | `sjds/sampler.py`, `v3/core.py`, `v3/t1.py`, `v3/run.py` |
| | Type 2: 조건 고정 CART(리프 100) | `v3/extend.py`(two) |
| | Type 3: 로그 빈도 추세 + 로지스틱(C=0.25) + λ 기울이기, 디코더 CART(리프 50) | `v3/extend.py`(build, decoder) |
| | Shoppers 세 유형 | `shoppers.py`(Type 1, 1215 분할), `v3/shop_gen.py` |
| d′ · 검증·혼합 | 등록 조합 재추출, 98/1/1 혼합, 행 추적 | `v3/run.py`, `v3/audit.py`, `v3/shop_gen.py` |
| e · 평가 | Pair TVD, C2ST, TSTR, 학습 행 일치율 | `sjds/evaluate.py`, `v3/score.py`, `v3/benchmark.py` |
| | 가린 조합 복원 | `v3/hold.py` |
| | Type 3 추세 | `v3/score.py` |
| | Shoppers 평가 | `v3/shop_score.py` |
| 베이스라인 | CTGAN·TVAE(100 epoch), TabDDPM(5,000 step) | `v2/bench.py`, `v2/eval.py`, `v2/ddpm_lib.py`, `v3/base_train.py`, `v3/base_score.py` |
| UMAP | 2D 공통 좌표 | `v3/maps.py` → `v3/plot.py` |
| | Shoppers 2D | `v3/shop_maps.py` → `v3/shop_plot_auto.py` |
| | 3D | `v3/maps3d.py`, `v3/shop_maps3d.py` → `v3/plot3d.py`, `v3/plot_v3only.py` |
| | 베이스라인 | `v3/maps_base.py` → `v3/plot_base.py` |
| 보고서 | 결과 문서 생성 | `report.py`, `execute.py`, `start.py`, `ablate.py` |

## 실행

```bash
# Adult / Credit
for d in adult default; do
  python online.py $d 2 3                   # Type 2·3 LLM 제안 (단계별 재시도는 propose/families/conditional.py)
  python start.py $d                        # 생성·평가·복원·UMAP을 execute.py로 일괄 실행
done

# Shoppers (자동 축 Administrative, Type 2 쌍 ≥20)
python shoppers.py                         # Type 1 (gpt-4.1-mini 카드 15개)
python -m v3.shop_llm                      # Type 2·3 LLM 단계 (호출 상한 T2 10회, T3 4회, 비용 상한 $0.8)
python -m v3.shop_gen
python -m v3.shop_score
python -m v3.shop_maps && python -m v3.shop_plot_auto

# 베이스라인 재학습과 점수
for d in adult default shoppers; do for m in CTGAN TVAE TabDDPM; do python -m v3.base_train $d $m; done; done
python -m v3.base_score adult default shoppers

# UMAP: Real vs v3 (2D·3D, GIF, HTML) / 베이스라인 2D
python -m v3.maps3d adult && python -m v3.maps3d default && python -m v3.shop_maps3d
python -m v3.plot_v3only
for d in adult default shoppers; do python -m v3.maps_base $d; done
python -m v3.plot_base adult default shoppers
```

## 저장소에 넣지 않은 것

- **제외한 파일:** `.env`, API 키, 원자료, 생성 표(`v3/<dataset>/`, `v3/shoppers_auto/gen/`, `v3/baselines/`), LLM 요청·응답 전문, tab-ddpm 클론.
- **포함한 파일:** 등록된 카드는 `final/*/` 아래와 상위 폴더의 `../cards/`에 있다.
