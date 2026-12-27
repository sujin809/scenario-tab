"""Screen projected gaps using only the training fold. No ranking by evaluator results."""
import sys,json
from itertools import combinations
import numpy as np
import pandas as pd
from prepare import HERE,OUT,NAMES,RES
from hypotheses import library as initial_library,ORDER,entropy_gap,states,mask
from scenarios import TARGET,FUTURE,check_event,extra_cut

def library(name,t):
    c=initial_library(name,t)
    if name=='Credit':
        for i in range(6,2,-1):
            for key,label,cut in [('positive','청구액 양수',0),('zero','청구액 0',[0])]:
                c[f'{key}{i}']=(f'{10-i}월 {label}',f'BILL_AMT{i}',cut,'b')
    return c

def outcomes(name,t,train):
    first=check_event(name,t,extra_cut(name,train))
    if name=='Credit':second=t.BILL_AMT2.to_numpy()>0
    if name=='Adult':second=t['capital-loss'].to_numpy()>0
    if name=='Shoppers':second=t.ExitRates.to_numpy()>train.ExitRates.median()
    return np.column_stack([first,second])
TESTS={'Adult':['자본이득 양수','자본손실 양수'],'Shoppers':['상품 체류시간이 학습 중앙값 초과','종료율이 학습 중앙값 초과'],
       'Credit':['8월 납부액 0','8월 청구액 양수']}
def shift_counts(keys,ev):
    times=[int(k[-1]) for k in keys if k[-1].isdigit()]
    out=[]
    for delta in range((3 if any(k.startswith(("positive","zero")) for k in keys) else 2)-min(times),7-max(times)):
        if delta==0:continue
        a,b,c=[ev[k[:-1]+str(int(k[-1])+delta)] if k[-1].isdigit() else ev[k] for k in keys]
        out.append(int((a&b&c).sum()))
    return out

def profile(name,t):
    t=t.drop(columns=[TARGET[name],'PageValues',*FUTURE],errors='ignore')
    c=library(name,t)
    ev={key:mask(t[k],v).astype('int8') for key,(_,k,v,_) in c.items() if k!='ExitRates'}
    keys=sorted((k for k,x in ev.items() if min(x.sum(),len(t)-x.sum())>=50),key=lambda k:(ORDER[name]+[f"BILL_AMT{i}" for i in range(6,2,-1)]).index(c[k][1]))
    half=np.random.default_rng(1227).permutation(len(t))<len(t)//2
    rows=[]
    for a,b,d in combinations(keys,3):
        cols=tuple(c[k][1] for k in (a,b,d))
        if len(set(cols))!=3:continue
        if name=='Credit' and sum(k.startswith('BILL') for k in cols)>1:continue
        if name=='Shoppers' and not any(k in cols for k in ('ProductRelated','Administrative','Informational')):continue
        h=np.bincount(4*ev[a]+2*ev[b]+ev[d]+8*half,minlength=16).reshape(2,8)
        rows.append(((a,b,d),cols,h))
    h=np.stack([x[2] for x in rows])
    total=h.sum(1)
    gap=entropy_gap(total)
    lower=entropy_gap(h).min(axis=1)
    # At least 5 near examples per partial condition and half. Counts exclude the full triple.
    ok=(lower>0.0001)&(gap*3000>=len(t)*.5)&(h[:,:,[6,5,3]].min(axis=(1,2))>=5)
    ranked=sorted(np.flatnonzero(ok),key=lambda i:-lower[i]/np.sqrt(1+gap[i]+total[i,7]))
    shifts={}
    excluded=[]
    for i in ranked:
        if name!='Credit':continue
        shifts[i]=shift_counts(rows[i][0],ev)
        if total[i,7]==0 and sum(shifts[i])<5:excluded.append(i)
    candidates=[i for i in ranked if i not in excluded]
    chosen=[]
    used=set()
    for missing in [True,False]:
        for i in candidates:
            if missing and total[i,7]:continue
            key,cols,_=rows[i]
            if cols in used:continue
            used.add(cols)
            chosen.append(i)
            if len(chosen)>=(6 if missing else 12):break
    if len(chosen)<3:raise ValueError('abstain: insufficient eligible options')
    y=outcomes(name,t,t)
    opts={}
    for i in chosen:
        key,cols,_=rows[i]
        supported=np.vstack([ev[k] for k in key]).sum(axis=0)==2
        o=dict(events=[c[k][0] for k in key],observed=int(total[i,7]),expected=round(float(gap[i]+total[i,7]),2),
               only_two=total[i,[6,5,3]].tolist(),min_half_gap=round(float(lower[i]),2),
               other_rates_pct=(100*y[supported].mean(0)).round(2).tolist())
        if name=='Credit':o['same_pattern_other_start_counts']=shifts[i]
        opts['+'.join(key)]=o
    audit=dict(screened=len(ranked),vetoed=len(excluded),eligible=len(candidates),missing=sum(int(total[i,7]==0) for i in candidates),
               offered=len(opts))
    return dict(table=name,rows=len(t),checks=TESTS[name],training_rates_pct=(100*y.mean(0)).round(2).tolist(),options=opts),audit

def payload(p):
    instructions="""Choose exactly three distinct scenario keys in priority order using only this one training table. Prefer a plausible zero-observed option for the primary if available, with strong evidence and coherent independent behavior. Use different mechanisms. The group will consist solely of people satisfying ALL THREE conditions. observed counts this intersection. expected is pairwise maximum entropy, not truth. only_two gives counts satisfying exactly AB, AC, BC in that order, min_half_gap is the weaker of two independent training half deficits. For Credit, temporal analogues refer to the same spacing at another starting month. 0 at every other start is weak evidence. other_rates_pct measures the two checks among people meeting exactly two conditions. For each option predict whether each check will be higher or lower than training_rates_pct if all three hold. These are falsifiable implications, never forced. Give a short plausible Korean hypothesis and one short Korean sentence explaining a possible failure using evidence. Do not turn a missing triple into a statement about an entire variable. Do not claim causation or add target outcomes. Use keys exactly.
"""
    direction=dict(type='string',enum=['higher','lower'])
    props=dict(triple=dict(type='string',enum=list(p['options'])),hypothesis_ko=dict(type='string'),
               risk_ko=dict(type='string'),first=direction,second=direction)
    item=dict(type='object',properties=props,required=list(props),additionalProperties=False)
    schema=dict(type='object',properties={'plans':dict(type='array',items=item,minItems=3,maxItems=3)},required=['plans'],additionalProperties=False)
    return dict(model='openai/gpt-4.1-mini',temperature=.4,seed=1227,max_tokens=1400,
                provider={'require_parameters':True,'max_price':{'prompt':.41,'completion':1.61}},
                response_format=dict(type='json_schema',json_schema=dict(name='plans',strict=True,schema=schema)),
                messages=[dict(role='user',content=instructions+json.dumps(p,ensure_ascii=False,separators=(',',':')))])

def getplans(n,g):
    t=pd.read_pickle(OUT/n/f'train{g}.pkl')
    path=HERE/'plans'/f'{n}_{g}'
    p,_=profile(n,t)
    assert json.loads(path.with_suffix('.input.json').read_text())==payload(p)
    plans=json.loads(path.with_suffix('.output.json').read_text())['plans']
    assert len(plans)==len(set(a['triple'] for a in plans))==3
    assert all(a['triple'] in p['options'] and all(a[k] in ('higher','lower') for k in ('first','second')) for a in plans)
    return t,plans

if __name__=='__main__':
    audit=[]
    for n in NAMES:
        for g in range(5):
            p,record=profile(n,pd.read_pickle(OUT/n/f'train{g}.pkl'))
            txt=json.dumps(payload(p),ensure_ascii=False,separators=(',',':'))
            path=HERE/'plans'/f'{n}_{g}.input.json'
            assert not path.exists() or txt==path.read_text()
            assert len(txt.encode())<15000
            path.write_text(txt)
            audit.append(dict(dataset=n,fold=g,**record))
            print(n,g,record,len(txt.encode()),[k for k,v in p['options'].items() if not v['observed']],flush=True)
    pd.DataFrame(audit).to_csv(RES/'screen.csv',index=False)
