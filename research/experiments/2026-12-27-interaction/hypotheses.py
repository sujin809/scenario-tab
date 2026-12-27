"""Only training aggregates are admissible. Rank hypotheses once, before any evaluation."""
from prepare import HERE,OUT,NAMES
from scenarios import catalog,mask,TARGET,FUTURE,check_event,extra_cut
from itertools import combinations
import json
import numpy as np
import pandas as pd

SIGN=np.array([-1,1,1,-1,1,-1,-1,1])
def entropy_gap(hist):
    h=np.asarray(hist,dtype=float)
    lo=-h[...,SIGN>0].min(axis=-1)
    hi=h[...,SIGN<0].min(axis=-1)
    for _ in range(46):
        x=(lo+hi)/2
        cells=h+x[...,None]*SIGN
        go=np.prod(cells[...,SIGN>0],axis=-1)<np.prod(cells[...,SIGN<0],axis=-1)
        lo,hi=np.where(go,x,lo),np.where(go,hi,x)
    return (lo+hi)/2

def library(name,t):
    c=catalog(name,t)
    if name=='Credit':
        c={f'{key}{i}':(str(10-i)+'월 '+label.replace(' 표시',''),f'PAY_{i}',v,'ab')
           for i in range(6,1,-1) for key,(label,_,v,_) in c.items()}
    if name=='Adult':
        for key,label,v in [('service','기타 서비스직','Other-service'),('office','사무 지원직','Adm-clerical'),
             ('transport','운송직','Transport-moving'),('machine','기계 조작직','Machine-op-inspct'),
             ('farm','농림어업','Farming-fishing'),('tech','기술 지원직','Tech-support')]:
            c[key]=(label,'occupation',[v],'ab')
        c['divorce']=('이혼','marital-status',['Divorced'],'a')
        c['assoc']=('준학사','education',['Assoc-voc','Assoc-acdm'],'a')
    if name=='Shoppers':
        c.pop('noexit')
        c['typical']=('상품 페이지 1개 열람','ProductRelated',[1],'b')
        for month,label in [('May','5월'),('Mar','3월'),('Nov','11월'),('Dec','12월'),('Oct','10월')]:
            c[month]=(label+' 방문','Month',[month],'a')
    if name!='Shoppers':
        k,label=('age','연령') if name=='Adult' else ('LIMIT_BAL','한도')
        low,high=[int(t[k].quantile(p)) for p in [.25,.75]]
        c['low']=(f'{label} {low:,} 이하',k,-low-1,'a')
        c['high']=(f'{label} {high:,} 초과',k,high,'a')
    return c

ORDER={'Adult':['age','education','marital-status','workclass','occupation','hours-per-week'],
       'Credit':['LIMIT_BAL']+[f'PAY_{i}' for i in range(6,1,-1)],
       'Shoppers':['Month','Weekend','VisitorType','Informational','Administrative','ProductRelated','ExitRates','BounceRates']}
def states(t,c,p):
    a,b,d=(mask(t[c[key][1]],c[key][2]).astype('int8') for key in p.split('+'))
    return 4*a+2*b+d

def profile(name,t):
    t=t.drop(columns=[TARGET[name],'PageValues',*FUTURE],errors='ignore')
    c=library(name,t)
    ev={key:mask(t[k],v).astype('int8') for key,(_,k,v,_) in c.items()}
    order=ORDER[name]
    keys=sorted((key for key,x in ev.items() if min(x.sum(),len(x)-x.sum())>=50),key=lambda i:order.index(c[i][1]))
    half=np.random.default_rng(1227).permutation(len(t))<len(t)//2
    rows=[]
    for a,b,d in combinations(keys,3):
        cols=tuple(c[k][1] for k in [a,b,d])
        if len(set(cols))!=3 or 'b' not in c[d][3]:continue
        if cols[2] in ('workclass','VisitorType'):continue
        if cols[2]=='BounceRates' and 'ExitRates' in cols:continue
        counts=np.bincount(4*ev[a]+2*ev[b]+ev[d]+8*half,minlength=16).reshape(2,8)
        rows.append(('+'.join([a,b,d]),cols,counts))
    counts=np.stack([x[2] for x in rows])
    training=counts.sum(axis=1)
    gaps=entropy_gap(training)
    low=entropy_gap(counts).min(axis=1)
    # Compare missing and underrepresented events. Keep only changes of at least one generated row.
    valid=(low>1e-6)&(gaps*3000>=.5*len(t))
    strength=low/np.sqrt(training[:,7]+gaps.clip(min=0)+1)
    pool=sorted(np.flatnonzero(valid),key=lambda i:-strength[i])
    shortlist=[]
    seen=set()
    for missing in [True,False]:
        for i in pool:
            key,cols,_=rows[i]
            if missing and training[i,7]: continue
            if cols in seen:continue
            shortlist.append(i)
            seen.add(cols)
            if len(shortlist)>=(4 if missing else 12):break
    assert len(shortlist)>=3
    options={}
    for i in shortlist:
        key=rows[i][0]
        h=training[i]
        options[key]=dict(events=[c[k][0] for k in key.split('+')],observed=int(h[7]),
            expected=round(float(h[7]+gaps[i]),2),pair_counts=(h[[6,5,3]]+h[7]).tolist(),
            smaller_half_gap=round(float(low[i]),2))
        if name=='Credit' and not key.startswith(('low+','high+')):
            keys=key.split('+')
            shifted=[]
            for offset in range(2-int(keys[-1][-1]),7-int(keys[0][-1])):
                if offset==0:continue
                a,b,d=(ev[k[:-1]+str(int(k[-1])+offset)] for k in keys)
                shifted.append((a&b&d).sum())
            if shifted:options[key]['other_window_counts']=[int(m) for m in shifted]
    return dict(table=name,rows=len(t),options=options,
        unforced={'Adult':'positive capital gain','Credit':'zero August payment',
            'Shoppers':'total product time above training median'}[name],
        unforced_pct=round(100*check_event(name,t,extra_cut(name,t)).mean(),2))

def payload(p):
    msg="""Propose three different plausible under-observed subpopulations for this one training table, ranked best first. Each option has three simultaneous conditions in one record (Credit months are explicit). observed = triple count. expected = maximum entropy count if pair frequencies alone governed the table. pair_counts are AB, AC, BC. smaller_half_gap = smaller expected minus observed across two training halves. The intervention raises the triple while preserving all three pairs, by changing how the third behavior depends jointly on the first two. Prefer a plausible zero-observed option first if available, but avoid impossible combinations. Credit other_window_counts, if present, describe the same pattern at other start months. Beware zeros repeated in every window, which may be structural. Prioritize strong replicated evidence, a plausible real-world narrative and enough support to matter. Never claim a deficit proves existence, imply causality or use target labels. For each selection give a short Korean hypothetical situation, one Korean sentence explaining why the pair evidence supports exploring it, and predict if the unforced event is higher or lower there than in training. Use exact distinct option keys. No outside data.
"""
    item=dict(type='object',properties=dict(triple=dict(type='string',enum=list(p['options'])),
              situation_ko=dict(type='string'),reason_ko=dict(type='string'),forecast=dict(type='string',enum=['higher','lower'])),
              required=['triple','situation_ko','reason_ko','forecast'],additionalProperties=False)
    schema=dict(type='object',properties={'plans':dict(type='array',items=item,minItems=3,maxItems=3)},
                required=['plans'],additionalProperties=False)
    return dict(model='openai/gpt-4.1-mini',temperature=.4,seed=1227,max_tokens=1400,
                provider={'require_parameters':True,'max_price':{'prompt':.41,'completion':1.61}},
                response_format=dict(type='json_schema',json_schema=dict(name='plans',strict=True,schema=schema)),
                messages=[dict(role='user',content=msg+json.dumps(p,ensure_ascii=False,separators=(',',':')))])

def getplans(name,g):
    path=HERE/'plans'/f'{name}_{g}'
    t=pd.read_pickle(OUT/name/f'train{g}.pkl')
    p=profile(name,t)
    assert json.loads(path.with_suffix('.input.json').read_text())==payload(p)
    plans=json.loads(path.with_suffix('.output.json').read_text())['plans']
    assert len(plans)==3 and len({v['triple'] for v in plans})==3
    assert all(v['triple'] in p['options'] and v['forecast'] in ['higher','lower'] for v in plans)
    return t,plans

if __name__=='__main__':
    for n in NAMES:
        for g in range(5):
            p=profile(n,pd.read_pickle(OUT/n/f'train{g}.pkl'))
            raw=json.dumps(payload(p),ensure_ascii=False,separators=(',',':'))
            path=HERE/'plans'/f'{n}_{g}.input.json'
            assert not path.exists() or path.read_text()==raw
            path.write_text(raw)
            print(n,g,p['rows'],len(raw.encode()),[(o['observed'],round(o['expected']-o['observed'])) for o in p['options'].values()],flush=True)
