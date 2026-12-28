"""Compile reviewed measurement plans and calibrate existing Adaptive DAG candidates.
Reads only training-side inputs. The independent scoring pass is in evaluate_cases.py.
"""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/'2026-12-28-common'
PLANS = json.loads((HERE/'scenarios.json').read_text())
BLOCK = {'Revenue','PageValues','income','default','PAY_0','PAY_AMT1','BILL_AMT1'}
FIELDS = set('source question unmeasured scope target comparison match measure forecast expected forecast_direction'.split())


# These are the reviewed source-to-measurement bindings for this meeting.
# Broadening the scope requires a new explicitly reviewed plan, never a statistical search.
def confirm_binding(dataset, plan):
    reviewed = json.loads((HERE/"scenarios.json").read_text())[dataset]
    if plan != reviewed:
        raise ValueError("the operational definition changed after review")
    if plan['expected'] not in (1,-1) or plan['forecast_direction'] not in (1,-1):
        raise ValueError('missing direction')
    if plan['source'] not in (PREV/'hypotheses.tsv').read_text():
        raise ValueError('missing source sentence')


def make_view(frame, plan):
    """Only declared measurements enter the table. Refuse extra filters and role collisions."""
    if set(plan)!=FIELDS:
        raise ValueError('unrecognized or missing field')
    if plan['target'][0]!=plan['comparison'][0]:
        raise ValueError('the two arms must use a shared variable')
    roles = [plan[k][0] for k in ['target','measure','forecast']]+[plan['match']]
    scope = {s[0] for s in plan['scope']}
    if len(set(roles))!=4 or scope.intersection([roles[0],roles[2]]):
        raise ValueError('comparison, measurement, matching and forecast must be distinct')
    if (scope|set(roles)) & BLOCK:
        raise ValueError('future, outcome or unavailable input')
    def read(rule):
        name,op,v=rule
        x=frame[name]
        if op=='in':return x.isin(v)
        if op=='out':return ~x.isin(v)
        if op=='gt':return x>v
        if op=='value':return x
        raise ValueError(op)
    allow=pd.Series(True,index=frame.index)
    for test in plan['scope']:
        if test[0] in roles[1:] and test[0]!=plan['match'] and test[1:]!=['out',['?']]:
            raise ValueError('do not select on result')
        allow &= read(test)
    a,b=read(plan['target']),read(plan['comparison'])
    if (a & b).any():raise ValueError('overlap')
    mask=allow & (a | b)
    out=pd.DataFrame(dict(stratum=frame[plan['match']],target=a,
                          y=read(plan['measure']).astype(float),extra=read(plan['forecast']).astype(float)))
    out=out[mask]
    if out.isna().any().any() or not np.isfinite(out[['y','extra']]).all().all():
        raise ValueError('missing observations')
    return out


def by_stratum(v):
    """For each target, compare to all reference outcomes in the same stratum."""
    parts={}
    for key,g in v.groupby('stratum',sort=True):
        a=g[g.target]
        b=g[~g.target]
        if not len(a) or not len(b):continue
        y=np.sort(b.y.to_numpy())
        score=(np.searchsorted(y,a.y,'left')+np.searchsorted(y,a.y,'right'))/(2*len(y))
        parts[key]=(score,a.extra.to_numpy()-b.extra.mean(),len(b))
    return parts


def common(a,b):
    return {k:v for k,v in a.items() if k in b}


def summarize(parts, beta=0.):
    rows=[]
    for key,(score,extra,denom) in parts.items():
        weights=softmax(beta*score)
        rows.append((key,len(score),denom,weights@score,weights@extra,
                     len(score)**2*(weights@weights)))
    return pd.DataFrame(rows,columns=['stratum','n','control_n','prob','extra','sumsq'])


def avg(frame,stat='prob'):
    if frame.empty:return np.nan
    return np.average(frame[stat],weights=frame.n)


def calibrate(train,candidates,direction):
    """Minimize within-stratum KL at fixed training composition. No auxiliary outcome is used."""
    if not train or set(train)!=set(candidates):return '비교 불가',0.
    n=np.array([len(train[k][0]) for k in train])
    scores=[candidates[k][0] for k in train]
    target=np.average([v[0].mean() for v in train.values()],weights=n)
    if direction*(target-.5)<=0:return '공통 범위 방향 충돌',0.
    lower=np.average([x.min() for x in scores],weights=n)
    upper=np.average([x.max() for x in scores],weights=n)
    def error(b):
        return np.average([softmax(b*x)@x for x in scores],weights=n)-target
    if abs(error(0.))<1.e-12:return '이미 일치',0.
    if not lower<target<upper:return '후보로 구현 불가',0.
    bound=1.
    for _ in range(50):
        if error(-bound)<=0<=error(bound):break
        bound*=2
    else:return '해 없음',0.
    beta=brentq(error,-bound,bound)
    assert abs(error(beta))<1.e-9
    return '근거에 맞춰 조정',beta


def gate(values,sign):
    if not np.isfinite(values).all():return '비교 불가'
    oriented=sign*(np.array(values)-.5)
    if (oriented>0).all():return '방향 일치'
    if (oriented<0).all():return '반대 방향'
    return '방향 불안정'


def fit(t,candidate,p):
    v=make_view(t,p)
    train=by_stratum(v)
    half=np.random.default_rng(1227).permutation(len(t))<len(t)//2
    parts=[by_stratum(make_view(t.loc[h],p)) for h in (half,~half)]
    scores=[avg(summarize(a)) for a in (train,*parts)]
    status=gate(scores,p['expected'])
    sy=by_stratum(make_view(candidate,p))
    shared=common(train,sy)
    source=common(sy,shared)
    process,beta=calibrate(shared,source,p['expected']) if status=='방향 일치' else ('보류',0.)
    tstat=summarize(train)
    r=summarize(shared)
    init=summarize(source)
    final=summarize(source,beta)
    result=dict(target=int(v.target.sum()),comparison=int((~v.target).sum()),
                eligible=int(tstat.n.sum()),matched_comparison=int(tstat.control_n.sum()),
                prob=scores[0],half_a=scores[1],half_b=scores[2],extra=avg(tstat,'extra'),
                status=status,process=process,beta=beta,common_target=int(r.n.sum()),
                common_goal=avg(r),candidate_target=int(final.n.sum()),
                effective_target=final.n.sum()**2/final.sumsq.sum() if len(final) else np.nan)
    for suffix,f in [('before',init),('after',final)]:
        for col in ('prob','extra'):
            result[col+'_'+suffix]=avg(r.merge(f[['stratum',col]],on='stratum',suffixes=('_t','')),col)
    if process=='근거에 맞춰 조정':assert abs(result['common_goal']-result['prob_after'])<1.e-8
    return result


def old_audit():
    r=pd.read_csv(PREV/'results/rules.csv')
    r['audit']=np.select([r.omit.notna(),r.target.isna(),(r.target-r.base)*(r.local-r.base)<0,
                          (r.target-r.base)*(r.local-r.base)>0],
                         ['명세 보류','관계 조정 생략','반대 방향','방향 일치'],default='변화 없음')
    r[['dataset','fold','rank','situation','scenario','x_label','y_label','base','local','target','audit']].to_csv(
        HERE/'previous_rules.csv',index=False)


if __name__=='__main__':
    old_audit()
    root=Path(os.environ['W'])/'input'
    rows=[]
    for name,p in PLANS.items():
        confirm_binding(name,p)
        for i in range(5):
            t=pd.read_pickle(root/name/f'train{i}.pkl')
            sy=pd.read_pickle(root/name/f'fold{i}'/'reference.pkl')
            assert len(sy)==90000
            rows.append(dict(dataset=name,fold=i,**fit(t,sy,p)))
    frame=pd.DataFrame(rows)
    frame.to_csv(HERE/'training.csv',index=False)
    print(frame[['dataset','fold','target','eligible','prob','half_a','half_b','status','process','prob_before','prob_after']].round(4).to_string(index=False))
