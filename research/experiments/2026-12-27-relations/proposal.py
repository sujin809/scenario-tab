"""Generate small independent training-only packets. Costs are controlled in call.py."""
from pathlib import Path
import json,os,itertools
import numpy as np
import pandas as pd
from propose import library,states,mask,profile
from tables import NAMES,OUT,TARGET
from scenarios import FUTURE
BASE=Path(__file__).resolve().parent
LAST=BASE.parent/'2026-12-27-conditional-groups'
SRC=Path(os.environ['SRC'])
RES=BASE/'results'
JOBS=[(n,g) for n in NAMES for g in range(5)]
def load(n,g):
    return pd.read_pickle(SRC/n/f'train{g}.pkl')
def packet(n,g,kind):
    return BASE/'plans'/f'{n}_{g}.{kind}.json'
def levels(n,t):
    # Label, source column and cut. No outcome or future column.
    d={}
    def put(key,k,label,v):
        d[key]=(label,k,v)
    def med(key,k,label):
        q=float(t[k].median())
        put(key,k,f'{label} {q:g} 초과',q)
    if n=='Adult':
        med('age','age','나이')
        put('work','hours-per-week','주 40시간 초과',40)
        put('edu','education','학사 이상',['Bachelors','Masters','Doctorate','Prof-school'])
        put('gain','capital-gain','자본 이득 있음',0)
        put('loss','capital-loss','자본 손실 있음',0)
        put('job','occupation','관리·전문직',['Exec-managerial','Prof-specialty'])
        put('private','workclass','민간 고용',['Private'])
        put('spouse','marital-status','배우자와 동거',['Married-civ-spouse','Married-AF-spouse'])
        put('family','relationship','부모와 거주하는 자녀',['Own-child'])
    if n=='Credit':
        for i in range(2,7):
            put('paid'+str(i),'PAY_AMT'+str(i),f'{10-i}월 납부액 양수',0)
            put('bill'+str(i),'BILL_AMT'+str(i),f'{10-i}월 청구액 양수',0)
            med('above'+str(i),'BILL_AMT'+str(i),f'{10-i}월 청구액')
            med('amount'+str(i),'PAY_AMT'+str(i),f'{10-i}월 납부액')
        med('limit','LIMIT_BAL','신용 한도')
        med('age','AGE','나이')
    if n=='Shoppers':
        med('time','ProductRelated_Duration','상품 체류 시간')
        med('pages','ProductRelated','상품 페이지 수')
        med('exit','ExitRates','종료율')
        put('bounce','BounceRates','이탈률 양수',0)
        put('info','Informational','정보 페이지 방문',0)
        put('admin','Administrative','계정 페이지 방문',0)
        put('back','VisitorType','재방문',['Returning_Visitor'])
        put('weekend','Weekend','주말 방문',['True'])
        put('adminTime','Administrative_Duration','계정 페이지 체류 시간 양수',0)
        put('infoTime','Informational_Duration','정보 페이지 체류 시간 양수',0)
    return d

def pairs(n):
    if n=='Adult':
        return [('age','work'),('edu','gain'),('age','gain'),('work','gain'),('edu','work'),('job','work'),('age','family'),('age','edu'),('age','private'),('edu','private'),('private','work'),('job','gain'),('private','gain'),('job','loss'),('edu','loss'),('work','loss'),('private','loss'),('age','loss'),('family','work'),('family','gain'),('family','loss'),('edu','family'),('family','private'),('family','job')]
    if n=='Credit':
        return [(x+str(i),y+str(i-1)) for x,y in [('bill','paid'),('above','amount'),('paid','paid'),('amount','amount')] for i in range(3,7)]+[('limit','amount2'),('age','paid2')]
    return [('pages','exit'),('time','exit'),('bounce','exit'),('pages','time'),('admin','time'),('info','time'),('admin','exit'),('info','exit'),('back','exit'),('back','time'),('weekend','time'),('weekend','exit'),('bounce','adminTime'),('pages','adminTime'),('adminTime','infoTime'),('back','adminTime'),('weekend','adminTime'),('weekend','infoTime'),('bounce','time'),('weekend','bounce'),('admin','info'),('info','pages'),('admin','pages')]

def code(t,d,key):
    return sum((2-j)*mask(t[d[k][1]],d[k][2]).astype(int) for j,k in enumerate(key.split('/')))
def cells(a):
    return np.bincount(a,minlength=4).reshape(2,2)
def delta(h):
    if min(h.sum(1))==0:return np.nan
    u=h[:,1]/h.sum(1)
    return float(u[1]-u[0])
def select(n,t):
    clean=t.drop(columns=[TARGET[n],'PageValues',*FUTURE],errors='ignore')
    # Reuse the pre-existing candidate screen, including the time-window check.
    p=profile(n,clean)[0]
    d=levels(n,clean)
    cat=library(n,clean)
    metrics={}
    for a,b in pairs(n):
        key=a+'/'+b
        val=code(clean,d,key)
        metrics[key]=({d[a][1],d[b][1]},val,delta(cells(val)))
    options={}
    for k,o in list(p['options'].items())[:10]:
        used={cat[h][1] for h in k.split('+')}
        near=np.isin(states(clean,cat,k),[3,5,6])
        scores={}
        for key,(cols,y,base) in metrics.items():
            if used&cols or not np.isfinite(base):continue
            h=cells(y[near])
            size=h.sum(axis=1)
            if min(size)<5 or min(h.sum(0))<3:continue
            local=delta(h)
            strength=(abs(local-base)+.1*abs(local))*np.sqrt(min(size)/(min(size)+100))
            scores[key]=(strength,[round(100*base,2),round(100*local,2),int(min(size))])
        valid=[(x,y) for x,y in itertools.combinations(scores,2) if not metrics[x][0]&metrics[y][0]]
        if not valid:continue
        x,y=max(valid,key=lambda e:sum(scores[j][0] for j in e))
        options[k]=dict(events=o['events'],observed=o['observed'],expected=o['expected'],partial=o['only_two'],
              relations={j:scores[j][1] for j in (x,y)})
        if n=='Credit':options[k]['analogues']=o['same_pattern_other_start_counts']
    assert len(options)>=3,(n,len(options))
    used={q for a in options.values() for key in a['relations'] for q in key.split('/')}
    return dict(table=n,training_size=len(clean),variables={k:v[0] for k,v in d.items() if k in used},options=options)

def payload(p):
    prompt="""Propose exactly 3 DISTINCT scenario triples ranked by evidence from this ONE training table. Include up to three zero-observed candidates first whenever available; then use the strongest deficits with diverse mechanisms. observed is all three events, expected is estimated from pairs by maximum entropy, partial is counts of exactly two. Credit analogues are counts in other months. A missing observation is not proof of impossibility. Each triple has two available relationships outside its defining columns. For X/Y define D = percent Y when X is true MINUS percent Y when X is false. Numbers are [D overall, D among those satisfying exactly two events, smaller subgroup count]. Pick the most interpretable of these two keys to model (model_pair); the other key will be reserved for evaluation without adjustment. Predict if D for EACH will be higher or lower than its overall D in the proposed population. Give a short Korean population hypothesis grounded in events and a Korean rationale for the directional predictions. Never claim causality. Use only the exact keys in that option. Output no rows or outcome labels.
"""
    direction=dict(type='string',enum=['higher','lower'])
    props=dict(triple=dict(type='string',enum=list(p['options'])),model_pair=dict(type='string',enum=sorted({k for o in p['options'].values() for k in o['relations']})),
        model_change=direction,test_change=direction,hypothesis_ko=dict(type='string'),rationale_ko=dict(type='string'))
    schema=dict(type='object',properties=dict(plans=dict(type='array',minItems=3,maxItems=3,items=dict(type='object',properties=props,required=list(props),additionalProperties=False))),required=['plans'],additionalProperties=False)
    return dict(model='openai/gpt-4.1-mini',temperature=.3,seed=1227,max_tokens=1500,provider={'require_parameters':True,'max_price':{'prompt':.41,'completion':1.61}},response_format=dict(type='json_schema',json_schema=dict(name='relations',strict=True,schema=schema)),messages=[dict(role='user',content=prompt+json.dumps(p,ensure_ascii=False,separators=(',',':')))])
def proposals(n,g):
    p=json.loads(json.loads(packet(n,g,'input').read_text())['messages'][0]['content'].splitlines()[-1])
    plans=json.loads(packet(n,g,'output').read_text())['plans']
    assert len(set(a['triple'] for a in plans))==3
    for a in plans:
        option=p['options'][a['triple']]
        x,y=option['relations']
        a['repaired']=a['model_pair'] not in (x,y)
        if a['repaired']:a['model_pair']=x
        a['test_pair']=y if a['model_pair']==x else x
        a.update(option)
    return plans
if __name__=='__main__':
    for n,g in JOBS:
        p=select(n,load(n,g))
        b=json.dumps(payload(p),ensure_ascii=False,separators=(',',':'))
        assert len(b.encode())<15000
        f=packet(n,g,'input')
        if f.exists():assert f.read_text()==b
        else:f.write_text(b)
        print(n,g,len(b.encode()),len(p['options']),sum(not o['observed'] for o in p['options'].values()),flush=True)

def evaluation_files():
    # Enable only in the evaluation process. Generators resolve only SRC training files.
    import shutil
    for n,g in JOBS:
        dst=OUT/n
        dst.mkdir(exist_ok=True,parents=True)
        for f in [f'train{g}.pkl',f'hidden{g}.pkl']+(['labels1227.npy','layout.npy','embedding.pkl'] if g==0 else []):
            if not (dst/f).is_file():shutil.copyfile(SRC/n/f,dst/f)
