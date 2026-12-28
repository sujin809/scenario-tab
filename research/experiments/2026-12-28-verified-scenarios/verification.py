"""Post-DAG checks. Only reduced training data, the frozen statement and proposed rows enter."""
import numpy as np
import pandas as pd
from sjds.common import violations
from tables import metadata,SEEDS
from generate_types import keyed,flags
from aligned import direct,PLANS,pair_scores
from specification import make_view
from discover import h

def decide(structural,anchor,evidence,main,extra,independent=True):
    if not structural:
        return '제외','조건·스키마·학습 행 중복 검사 실패'
    reasons=[]
    if not anchor:reasons.append('상황의 핵심 단서 또는 사전 검토 불충분')
    if evidence!='방향 일치':reasons.append('학습 근거 '+str(evidence))
    if not independent:reasons.append('조건·관계·추가 행동 사이에 열 중복')
    for values,label in [(main,'관계'),(extra,'추가 행동')]:
        if len(values)!=3 or not np.isfinite(values).all():
            reasons.append(label+' 비교 불가')
        elif min(values)<=0:
            reasons.append(label+' 예측 방향이 한 번 이상 어긋남')
    return ('보류',' / '.join(reasons)) if reasons else ('통과','학습 근거와 두 예측의 방향이 세 번 모두 일치')

def effect(n,t,df,p):
    """Signed changes. Positive means the direction in the frozen hypothesis."""
    if not len(df):return np.nan,np.nan
    _,d=h.lexicon(n,t)
    if direct(p):
        plan=PLANS[n]
        vals=list(pair_scores(t,df.reset_index(drop=True),plan))
        if not vals:return np.nan,np.nan
        v=make_view(t,plan)
        w=make_view(df.reset_index(drop=True),plan)
        ref=v[~v.target].groupby('stratum').extra.mean()
        ids=np.concatenate([r[0] for r in vals])
        target=w.loc[ids]
        extra=(target.extra-target.stratum.map(ref)).mean()
        return (np.concatenate([r[1] for r in vals]).mean()-.5)*plan['expected'],extra*plan['forecast_direction']
    def assoc(x):
        return h.delta(h.cells(h.code(x,d,p['relation'])))
    _,col,cut=d[p['z']]
    sign=lambda key:1 if p[key]=='higher' else -1
    return (assoc(df)-assoc(t))*sign('direction'), (h.mask(df[col],cut).mean()-h.mask(t[col],cut).mean())*sign('prediction')

def verify(n,train,query,draws,status,p):
    t=h.clean(n,train)
    c,d=h.lexicon(n,t)
    c.update(query)
    token=p['triple']
    fields={v[1] for v in query.values()}
    count=np.bincount(h.states(t,c,token),minlength=8)
    support=int(count[[3,5,6]].min())
    anchor=bool(set(h.concepts(n,c).get(p['anchor'],[]))&set(query))
    anchor=anchor and p['plausible'] and p['compatible'] and p['reasoned']
    schema=train.drop(columns='PageValues',errors='ignore')
    keys=keyed(schema)
    if direct(p):
        spec=PLANS[n]
        zcol=spec['forecast'][0]
        rel=spec['question']
        extra_label={'Credit':'8월 양수 납부','Adult':'부모와 거주하는 자녀','Shoppers':'정보 페이지 방문'}[n]
        prediction=spec['forecast_direction']
        xy={spec[k][0] for k in ['target','measure']}
    else:
        x,y,z=[d[p[k]] for k in 'xyz']
        zcol=z[1]
        xy={x[1],y[1]}
        rel=x[0]+' → '+y[0]+(' 차이 증가' if p['direction']=='higher' else ' 차이 감소')
        extra_label=z[0]
        prediction=1 if p['prediction']=='higher' else -1
    extra_label+=' 증가 예상' if prediction==1 else ' 감소 예상'
    independent=zcol not in fields|xy and not bool(fields&xy)
    hard=len(fields)==3 and count[7]==0 and support>=10 and len(draws)==3
    logs=[]
    for seed,df in zip(SEEDS,draws):
        same=df.columns.is_unique and set(df)==set(schema) and len(df)>0
        if not same:
            hard=False
            logs.append(dict(seed=seed,generated=len(df),invalid=len(df),copies=0,relation_change=np.nan,extra_change=np.nan))
            continue
        bad=(h.states(df,c,token)!=7)|violations(df,metadata(n)['rules'])|df.isna().any(axis=1).to_numpy()
        copies=int(flags(df.loc[:,schema.columns],keys).sum())
        hard=hard and not bad.any() and not copies
        m,e=effect(n,t,df,p) if not bad.any() else (np.nan,np.nan)
        logs.append(dict(seed=seed,generated=len(df),invalid=int(bad.sum()),copies=copies,
                         relation_change=m,extra_change=e))
    signed=[r['relation_change'] for r in logs]
    extra=[r['extra_change'] for r in logs]
    result,reason=decide(hard,anchor,status,signed,extra,independent)
    rec=dict(situation=p['situation'],condition=p['scenario'],support=support,train_hits=int(count[7]),
             structural=bool(hard),anchor=bool(anchor),independent=independent,training=status,
             relation=rel,extra=extra_label,relation_matches=sum(x>0 for x in signed),
             extra_matches=sum(x>0 for x in extra),decision=result,reason=reason,caution=p['caution'])
    return rec,logs
