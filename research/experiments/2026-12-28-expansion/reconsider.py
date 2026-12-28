"""Bind the in-conversation review to final clauses and measurements, without outcomes."""
from design import *
from aligned import direct, PLANS as DIRECT
# Each line is one source hypothesis. Left and right entries review the final
# specified and proposed contexts separately. ! marks a proxy gap in the joint claim.
notes="""C01 미사용 두 번과 전액 납부가 교대로 나타남|8월 미사용만으로 납부 주기는 알 수 없어 청구와 후속 납부로 검증
C02 8월 이월은 관측되나 6월 이월 비교층은 별도로 확인|5월 이월 후 6월 이월 비교층이 있는 경우만 해석
C03 두 차례 연체와 이월을 통해 불규칙 납부를 검토|4월 연체 후 전액 납부로 전환했으므로 지속 연체로 해석하지 않음
C11 7월 청구 공백 직전과 직후 납부를 비교|5월 청구 공백 후 연체가 이어진 경우의 납부를 비교
C12 전액 납부 후 미사용을 포함하므로 일시 정산 가능|8월 전액 납부와 납부액 0의 기준월을 구분하고 6월 청구와 7월 납부로 확인
C13 낮은 한도와 청구 재개는 관측되나 납부 의도는 확인 불가|-
C21 연체 사이에 이월이 있어 납부 지연을 검토|6월 연체 직후 청구 반응을 검토하며 한도는 맥락으로만 취급
C22 미사용이 반복되며 보조 카드 여부는 확인 불가|4월 미사용 후 이월이 나타나 정산 간격을 확인
C23 높은 한도와 이월은 확인되나 다른 카드 보유는 확인 불가|-
C31 6월 청구 후 8월 이월까지 납부가 이어지는지 확인|6월 이월 뒤 8월 미사용이 있으므로 사용과 납부를 구분
C32 사용 공백 사이 한 차례 완납이 있어 납부 규모 차이를 확인|연체 후 전액 납부로 전환했으므로 월별 변동으로 검토
C33 미사용 뒤 청구가 재개된 시간 순서를 이용|미사용 후 이월이 발생한 시점의 납부 차이를 검토
C42 두 차례 연체는 관측되지만 자금 부족의 원인은 확인 불가|7월 청구 공백 뒤 연체가 나타나며 자금 부족은 가설로 유지
C43 7월 청구와 8월 이월은 확인되며 상환 의도는 관측 불가|6월 이월 이후 큰 납부가 뒤따르는지 검토
A01 농림어업의 작업 시간과 가구 내 지위를 함께 검토하며 계절은 관측 불가|!기계 조작 자영업과 가구 독립의 연결이 약함
A02 기혼 청년의 단시간 근무와 직무를 검토하며 재취업 여부는 관측 불가|주 8시간인 기혼 청년의 학력과 직무를 비교하며 재취업은 확인 불가
A03 !기능직의 숙련도는 관측되지 않으며 부모 동거 예측 근거가 약함|!사별 및 주정부 소속으로 숙련도와 가구 역할을 함께 설명하기 어려움
A12 !사무직의 공공 근무 편성으로 자본 손실을 예측하기 어려움|!공공 판매직의 근로시간과 자본 손실의 연결이 약함
A13 !기혼 민간 판매직의 교대 편성에서 부모 동거 증가를 추론하기 어려움|!학력과 미혼이라는 단서는 있으나 판매직 교대와 부모 동거의 연결은 약함
A21 !48세 초과 미혼의 단시간 근무가 부모 동거 증가를 설명하지 못함|!별거 중 연방정부 근로자의 단시간 근무에서 부모 동거 증가를 추론하기 어려움
A22 농림어업 기혼 근로자의 연령과 근무시간을 비교하며 근속기간은 확인 불가|-
A31 주 40시간인 청년의 학력과 직무를 고용 형태별로 비교|-
A32 !이혼한 사무직이라는 조건에서 돌봄 사유와 독립 가구 여부를 확인하기 어려움|!이혼한 운송 자영업자의 돌봄과 가구 독립을 동시에 연결할 근거가 약함
A33 !청년 판매 자영업자의 영업 일정으로 자본 손실을 추정하기 어려움|!배우자 부재와 기계 조작 업무에서 자본 손실을 추정하기 어려움
A42 공공 장시간 근로자에서 직무를 비교하며 연령은 근속의 대리변수|!전문학위와 주 45시간에서 연령별 배치와 가구 역할의 근거가 약함
A43 !장시간 자영업자의 업무 수요는 관측되지 않고 학력과 직무의 관계를 별도 평가해야 함|-
S01 재방문 중 계정 이용과 적은 상품 탐색은 확인되며 검색 실패는 가설|열람 5회인 재방문에서 체류와 종료를 비교하고 유입 코드는 원인으로 해석하지 않음
S02 주말의 계정 방문 후 상품 탐색을 검토하며 실제 방문 순서는 미관측|주말 정보 페이지 5회와 상품 열람을 비교하며 브라우저는 배경으로만 취급
S03 첫 방문에서 상품 체류시간과 종료를 확인|정보 페이지 1회인 신규 방문의 상품 체류시간을 확인
S11 신규 방문자가 정보 페이지까지 본 경우의 종료를 검토|정보 페이지 방문 후의 탐색을 검토하며 유입 경로는 맥락으로만 취급
S12 계정 페이지와 소수 상품 열람이 함께 나타나며 방해 여부는 가설|상품 2개와 계정 페이지를 본 방문에서 체류에 따른 종료를 확인
S13 평일 계정 미방문에서 여러 상품 탐색에 따른 종료를 확인|-
S21 -|!주말 상품 하나의 체류시간으로 다른 활동 병행을 확인하기 어려움
S22 재방문과 상품 수를 이용하며 동일한 상품을 보았는지 확인 불가|주말 재방문에서 상품 수와 종료를 검토하며 운영체제로 비교 목적을 추정하지 않음
S23 적은 상품을 본 첫 방문에서 계정 페이지 없이 탐색한 경우를 비교|정보 페이지 4회라는 맥락에서 계정 미방문과 상품 체류를 비교
S31 첫 방문에서 상품 수에 따른 종료를 비교하며 메뉴 이해는 미관측|계정 페이지 8회를 포함해 첫 방문의 상품 수와 종료를 비교
S32 재방문한 소수 상품 탐색의 체류를 비교|상품 5개를 본 재방문에서 체류를 비교하며 유입 경로는 맥락으로만 취급
S33 계정 페이지 방문과 상품 탐색의 종료를 확인하며 기술적 문제는 가설|-
S41 -|상품 하나를 본 첫 방문에서 동일 열람 수의 재방문과 비교
S42 평일 계정 미방문에서 탐색 수와 종료를 비교하며 휴식 시간은 미관측|-
S43 정보 페이지 방문과 상품 체류를 비교하며 실제 탐색 순서는 확인 불가|상품을 적게 본 정보 페이지 방문자의 체류를 검토하며 브라우저는 맥락으로만 취급"""
NOTES={r.split(' ',1)[0]:r.split(' ',1)[1].split('|') for r in notes.splitlines()}

def inspect(key,t,card):
    n,g,j=key
    p,q=specification(key,t,card)
    text=NOTES[f'{n[0]}{g}{card.rank}'][0 if j else 1]
    assert text!='-'
    clean=h.clean(n,t)
    events,d=h.lexicon(n,clean)
    events.update(q)
    anchored=bool(set(h.concepts(n,events)[p['anchor']])&set(q))
    fields={x[1] for x in q.values()}
    if direct(p):
        plan=DIRECT[n]
        x,y,z=[plan[name][0] for name in ('target','measure','forecast')]
        relation=plan['question']
        extra={'Credit':'8월 양수 납부 증가','Adult':'부모 동거 자녀 비중 감소','Shoppers':'정보 페이지 방문 증가'}[n]
    else:
        x,y,z=[d[p[k]][1] for k in 'xyz']
        relation=d[p['x']][0]+'에 따른 '+d[p['y']][0]+(' 차이 증가' if p['direction']=='higher' else ' 차이 감소')
        extra=d[p['z']][0]+(' 증가' if p['prediction']=='higher' else ' 감소')
    separate=len({x,y,z})==3 and fields.isdisjoint({x,y,z})
    ok=anchored and separate and not text.startswith('!')
    # Rebuild the review, including its rationale, for this exact condition only.
    p.update(reasoned=ok,compatible=separate,plausible=anchored,caution=text.lstrip('!'),skip_change='')
    review=dict(**meta(key),rank=card.rank,condition=card.condition,situation=card.source,
                relation=relation,extra=extra,anchor_ok=anchored,separate=separate,reviewed_ok=ok,
                review=p['caution'],size=3000 if j else card.size)
    return p,q,review

if __name__=='__main__':
    rows=[]
    for key in JOBS:
        train=fit_table(key)
        for c in cards(key).itertuples():
            rows.append(inspect(key,train,c)[2])
    assert len(rows)==72
    pd.DataFrame(rows).to_csv(R/'review.csv',index=False)
