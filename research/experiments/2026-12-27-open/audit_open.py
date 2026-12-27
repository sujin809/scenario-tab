"""Descriptive checks of the link between GPT wording, generated rows and real behavior."""
from pathlib import Path
import pandas as pd
import numpy as np
import json
from open_plans import *
# Author review of situation_ko vs three executable attributes. No changes to any definition.
MISMATCH={
 ('Adult',0,3):'설명의 판매직 조건이 명세에 없음',
 ('Adult',3,1):'설명의 미혼 조건이 명세에 없음',
 ('Adult',3,2):'설명의 기혼 조건이 명세에 없음',
 ('Adult',3,3):'설명의 이혼 조건이 명세에 없음',
 ('Credit',0,1):'7월 청구액 대신 높은 한도가 들어가 낮은 한도와 모순',
 ('Credit',0,2):'설명은 8월, 명세는 7월 청구액 0',
 ('Credit',0,3):'설명은 연령, 명세는 신용 한도',
 ('Credit',1,2):'설명은 8월, 명세는 7월 청구액 0',
 ('Credit',1,3):'한도 기준 금액이 다름',
 ('Credit',2,2):'설명은 8월 청구액, 명세는 신용 한도',
 ('Credit',2,3):'설명은 5월 납부액, 명세는 신용 한도',
 ('Credit',3,2):'설명은 8월, 명세는 7월 청구액 0',
 ('Credit',3,3):'설명은 연령, 명세는 신용 한도',
 ('Shoppers',1,3):'설명의 상품 페이지 다수 열람 조건이 명세에 없음',
 ('Shoppers',4,1):'설명의 상품 페이지 소수 열람 조건이 명세에 없음',
 ('Shoppers',4,2):'설명의 상품 페이지 다수 열람 조건이 명세에 없음',
 ('Shoppers',4,3):'설명의 상품 페이지 1개 열람 조건이 명세에 없음'}
def audit():
    cases=pd.read_csv(RES/'cases.csv')
    out=[]
    for n,g in JOBS:
        t=train(n,g)
        c,d=lexicon(n,t)
        h=pd.read_pickle(SRC/n/f'hidden{g}.pkl')
        inp=json.loads(json.loads(packet(n,g,'input').read_text())['messages'][0]['content'].splitlines()[-1])
        for row in cases[(cases.dataset==n)&(cases.fold==g)].itertuples():
            p=plans(n,g)[row.rank-1]
            keys=row.triple.split('+')
            assert keys==[p[k] for k in 'abc']
            masks=[mask(t[c[k][1]],c[k][2]) for k in keys]
            counts=[int(m.sum()) for m in masks]+[int((masks[i]&masks[j]).sum()) for i,j in [(0,1),(0,2),(1,2)]]
            assert int(np.logical_and.reduce(masks).sum())==row.train_hits
            a=states(h,c,row.triple)==7
            assert int(a.sum())==row.held_hits
            local=t[states(t,c,row.triple)==7]
            D=row.x+'/'+row.y
            def stat(f):
                tab=cells(code(f,d,D))
                return int(min(tab.sum(1))),delta(tab)
            tr_min,tr_D=stat(local)
            hh_min,hh_D=stat(h[a])
            valid=bool(row.allocation and pd.isna(row.skip_change) and hh_min>=10)
            msg=MISMATCH.get((n,g,row.rank),'')
            out.append(dict(dataset=n,fold=g,group=row.group,rank=row.rank,scenario=row.scenario,
                   wording=row.situation_ko,discrepancy=msg,allocation=row.allocation,
                   count_a=counts[0],count_b=counts[1],count_c=counts[2],count_ab=counts[3],count_ac=counts[4],count_bc=counts[5],
                   observed=row.train_hits,hidden=row.held_hits,unlisted_numbers=row.not_in_counts,
                   train_min=tr_min,train_condition_D=tr_D,held_min=hh_min,held_condition_D=hh_D,
                   direction_hit=(hh_D-row.base)*(1 if row.direction=='higher' else -1)>0 if valid else np.nan,
                   generated_D=row.generated_D,matched_D=row.matched_D))
    pd.DataFrame(out).to_csv(RES/'wording.csv',index=False)

def summary():
    case=pd.read_csv(RES/'cases.csv')
    w=pd.read_csv(RES/'wording.csv')
    score=pd.read_csv(RES/'primary.csv')
    util=pd.read_csv(RES/'utility_primary.csv').query("scope=='집단별'")
    eq=pd.read_csv(RES/'equal.csv')
    dup=pd.read_csv(RES/'duplicates.csv')
    chg=pd.read_csv(RES/'changes.csv')
    out=[]
    for n in [*NAMES,'전체']:
        def sub(d):
            return d if n=='전체' else d[d.dataset==n]
        a,b,m,u,e,q,z=[sub(d) for d in (case,w,score,util,eq,dup,chg)]
        ok=a.allocation>0
        h=a.train_hits==0
        real=a.held_hits>0
        eligible=a.correct.notna()&ok
        t=m.mean(numeric_only=True)
        row=dict(dataset=n,proposals=len(a),accepted=int(ok.sum()),condition_absent=int(h.sum()),
            valid_absent=int((h&(a.omit!='조건 열 중복')).sum()),confirmed_absent=int((h&real).sum()),
            accepted_absent=int((ok&h).sum()),accepted_confirmed=int((ok&h&real).sum()),
            seen_confirmed=int((ok&~h&real).sum()),text_mismatch=b.discrepancy.notna().sum(),
            used_mismatch=(ok&b.discrepancy.notna()).sum(),unlisted=(a.not_in_counts>0).sum(),
            model_eligible=(ok&a.skip_change.isna()).sum(),model_judged=b.direction_hit.count(),model_correct=(b.direction_hit==True).sum(),
            check_judged=eligible.sum(),check_correct=(a.loc[eligible,'correct']==True).sum(),
            basic_coverage=t.basic_coverage,matched_coverage=t.matched_coverage,ours_coverage=t.ours_coverage,
            basic_precision=t.basic_precision,matched_precision=t.matched_precision,ours_precision=t.ours_precision,
            ours_pair=t.ours_pair,ours_unique=t.ours_unique,full_match=q.full_match.sum(),train_match=q.train_match.sum(),
            hidden_match=q.hidden_match.sum(),n=q.n.sum(),wins=u.won.sum(),positive_add=(u.add_max>0).sum(),
            gain_vs_basic=(m.ours_coverage>m.basic_coverage).sum(),gain_vs_matched=(m.ours_coverage>m.matched_coverage).sum())
        for arm in ['matched','ours']:
            for key in ['equal_pair','equal_coverage']:row[arm+'_'+key]=e[e.arm==arm][key].mean()
        for key in ['real_hits','repeat_hits','basic_hits','matched_hits','hits']:row[key]=u[key].mean()
        out.append(row)
    df=pd.DataFrame(out)
    df.to_csv(RES/'summary.csv',index=False)
    print(df.set_index('dataset').T.round(5).to_string())
if __name__=='__main__':audit(); summary()
