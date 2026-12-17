from pathlib import Path
import pandas as pd,json
lines=['# SJDS v3 · 2026-12-17','''## 판단

**전면 채택 보류.** Credit에서 가린 조합 복원과 신용한도 추세가 개선됐다. Adult에서는 가린 조합 복원과 외삽 분포가 악화됐다. 두 데이터 모두 핵심 변수의 연령당 기울기 오차가 감소했지만 전체 Pair TVD는 개선되지 않았다. Adult에서는 민간 근로자의 근로시간을 올리고 자영업자의 근로시간을 내린 결과 두 집단 평균이 모두 실측에서 멀어졌다. Credit에서는 남녀의 한도 평균이 모두 실측에 가까워졌다.

## 실행 조건

- 원본과 보관본은 상위 경로에 있다. sjds_archive/verify.py 통과. 기존 Type 1 요청·응답은 scenario-tab-1215/responses/1215에서 확인했다. Adult 22개 조건과 Credit 응답 전체가 일치했다. 원 프롬프트의 연령 범위가 더 넓어 엄격한 블라인드 검증에는 한계가 있다.
- 시드 1214–1218은 동일 분할의 반복 추출이다. 표는 시드별 평균 ± 표본 표준편차다. 각 유형은 시드당 1만 행, 혼합은 9,800/100/100행이다. 기존 Type 1 표는 신규 등록 조합이 0건이라 그대로 사용했다. 비교군에서 신규 조합과 겹친 행은 같은 표의 유효 행에서 재표집했다. 과거 등록 조합 제외 효과도 남는다. 보관된 SOTA는 지표만 있다.
- Type 1은 지지 수가 작은 집단부터 배정 후 최소 100행, 나머지는 s0이다. 조건을 함께 고정하고 CART 리프 최소 5로 생성했다. 국소 의존성은 전역 NMI와 집단 NMI를 n/(n+500) 가중치로 혼합해 열 순서에 반영했다. 통계 카드 원본·전역 순서를 추가했다. 통계 전역과 v2는 설계가 겹친다.
- Type 2는 첫 자유 제안에서 통과한 카드가 없었다. 이어 LLM이 쌍 빈도표의 값 ID 세 개를 고르거나 두 값에 여러 세 번째 값을 직접 지정했다. 마지막 요청에는 열 범위 힌트가 포함됐다. 단계별로 최대 3회씩 프롬프트를 바꿔 재시도해 최초 계획의 유형당 총 3회를 초과했다. 조합 전체를 미리 제시하지 않았다. 단일 ≥100, 쌍 ≥50, 교집합 0, 수치 열 ≤1, 쌍 NMI ≤0.35 및 유사도 검사를 적용했다. 두 데이터 모두 목표 3개 중 2개를 확보해 동일 비중으로 생성했다. CART 리프 최소 100, 두 조건 이상 일치하는 표에서 국소 의존성을 계산했다.
- Type 3은 초기 범위 오답을 보존하고 연령 범위를 명시한 조건부 제안이다. 10년 창, CART 리프 최소 50, C=0.25, 사분위 구간과 목표 결합 상태를 사용했다. 보류표 평가 전 λ를 0.25로 고정했다. 상태 추출 직전 p₀에 exp(λ × 방향 × 거리/8 × 정규화 구간 순위)를 곱하고 정규화했다. off=0, reverse=−0.25다. 세 군은 같은 연령·상태 균등난수를 사용하며 CART 난수는 분리했다.
- 열 쌍 TVD와 추세·상관 절대오차는 낮을수록 좋다. C2ST는 0.5에 가까울수록 좋다. coverage는 평가점의 다섯 번째 이웃까지의 해밍 거리 안에 합성점이 있는 비율이다. Type 3은 집단에 동일 가중치를 주며 양성률 기울기는 %p/세다.
''']
def table(d,fields):
 lines.append('| 방법 | '+' | '.join(fields)+' |')
 lines.append('|---|'+'---:|'*len(fields))
 for m,x in d.groupby(level=0):
  def fmt(c):
   v=x[c]
   return f'{v.mean():.4f} ± {v.std():.4f}' if v.notna().any() else '—'
  lines.append('| '+m+' | '+' | '.join(map(fmt,fields))+' |')
 lines.append('')
for n,title in [('adult','Adult'),('default','Credit')]:
 p=Path('v3')/n
 root=Path('final')/n
 read=lambda f:pd.read_csv(p/(f+'.csv'))
 get=lambda f:json.load(open(root/(f+'.json')))
 a=get('manifest')
 lines+=['## '+title,'',f"학습·관측 평가·외삽 평가 {a['split']}행. API {a['calls']}회, 공급자 집계 ${a['cost']:.7f}.",'','### Type 1','']
 table(read('benchmark').set_index('method'),['pair','c2st','auc','f1','copy','rules'])
 lines+=['raw / v1 / v3는 각각 LLM 카드 원본·전역·국소 순서다. statRaw / statGlobal / statLocal은 통계 카드에 대응한다. copy는 학습 행 완전 일치율이다.','']
 matched=read('matched')
 lines+=[f"두 조건 카드끼리 지지 수 비율 1.5 이내에서 로그 지지 수 차이를 최소화해 {matched.pair_id.nunique()}쌍을 연결했다. 쌍마다 같은 행 수를 뽑아 각 학습 집단과 비교했다. 집단의 의미와 난이도는 다르다.",'']
 table(matched.groupby(['method','seed']).mean(numeric_only=True),['pair_train'])
 lines+=['### Type 2','',f"반복·오류 포함 {a['proposed']:,}개 제안에서 등록률 {100*a['registered']/a['proposed']:.3f}%, 조건 사전 기준 중복률 {100*(1-a['distinct']/a['proposed']):.1f}%. 열 구성 2종 중 관측 평가에서 1종이 재발견됐다. 실제 건수가 적어 자연 미관측 집단의 분포 정확도는 판단하기 어렵다.",'']
 for j,c in enumerate(get('T2_accepted')):
  lines.append(f"- {c['uid']} · {c['conditions']} · 쌍 지지 수 {c['stats']['pairs']} · 평가 {a['observed_test'][j]}건 · v2 중복 {a['v2_overlap'][j]}")
 lines+=['','unique·cov2는 Type 2 고유 행 및 coverage 백분율이다. pair12는 99/1, pair_mix는 98/1/1 혼합과 관측 평가 간 거리다.','']
 table(read('expand').assign(method='v3').set_index('method'),['unique','cov2','pair1','pair12','pair_mix'])
 hold=read('hold')
 lines+=[f"동일 열 구성에서 관측된 {hold.drop_duplicates('card').n.sum():,}행을 숨기고 재학습했다. 조건 열을 뺀 복원 오차다. v1은 원본 순서, noLLM은 국소 통계, v3는 LLM 집단 보정이다. 가리기 전의 카드 정보를 사용했다.",'']
 table(hold.groupby(['method','seed']).mean(numeric_only=True),['marginal','pair'])
 lines+=['### Type 3','']
 for c,num in zip(get('T3_accepted'),a['external_n']):
  lines.append(f"- {c['conditions']} · {c['range']}세 · 보류 {num}명 · {c['core']} 방향 {c['shifts'][0]['direction']:+d}")
 lines+=['','v3는 shifts on이다. paired는 같은 시드의 on − off다. slope는 핵심 변수, rate는 양성률, rho는 Spearman 상관 오차다.','']
 d=read('trend').groupby(['mode','seed']).mean(numeric_only=True).reset_index()
 table(pd.concat([d,read('paired').assign(mode='paired')]).set_index('mode'),['tv','slope','rate','rho','core_error'])
 lines+=['![공통 UMAP](v3/'+n+'/'+title+'_v3.png)','']
 if n=='adult':
  lines+=['### Adult 생성 행 추적 · 시드 1214','']
  for k in [1,2,3]:
   f=f'v3_T{k}_1214'
   tr=read(f+'.trace')
   i=tr[tr.uid!='s0'].index[0]
   lines+=[f"- Type {k} · {tr.uid[i]} · {i+1}행 · {read(f).iloc[i].to_dict()}"]
  lines+=['']
lines+=['''## 재현과 추적

UMAP은 각 데이터셋의 Real과 세 방법을 함께 적합했다. Real은 관측 평가와 신규 외삽 집단을 합쳤다. v1·v2는 보관된 기존 집단을 쓰므로 그림에는 카드 선택 차이도 포함된다. 기존 고정 조건 비교는 ../sjds_archive/pilot/v3에 있다.

final 하위에 학습 해시, 요청·응답·거절 사유, 비용, 원응답 인덱스, 카드별 순서와 제거 기록이 있다. family와 conditional은 응답의 index번째 묶음 안 option번째 값을 쓴다. v3 하위의 trace.csv는 1부터 시작하는 행 번호로 연결된다. prob 파일은 상태별 확률과 변화 전후 기대값이다. trend.csv는 집단별 실측과 생성 값을 포함한다.

sjds_v3에서 기존 카드 캐시로 재현하는 명령이다. execute는 새 유형 생성·평가·복원·UMAP을 수행한다. benchmark와 match는 보관본과 추가 통계 카드 표를 사용한다.

```bash
source .venv/bin/activate
for dataset in adult default; do
  python execute.py "$dataset"
  python -m v3.benchmark "$dataset"
  python -m v3.match "$dataset"
  python -m v3.audit "$dataset"
done
python report.py
```
''']
Path('RESULTS.md').write_text('\n'.join(lines))
