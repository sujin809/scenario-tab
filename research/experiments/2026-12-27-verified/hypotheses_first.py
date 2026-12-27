"""Phase one sees only marginalized training data and variable definitions."""
from pathlib import Path
import json,os
import numpy as np
import pandas as pd
from open_plans import JOBS,NAMES,N,SEEDS,OUT,SRC,train,TARGET,FUTURE,states,mask,levels,cells,code,delta
from propose import library

BASE=Path(__file__).resolve().parent
RES=BASE/'results'
PRIOR=Path(os.environ['PRIOR'])
def packet(n,g,k):
    return BASE/'plans'/f'{n}_{g}.{k}.json'
def clean(n,t):
    return t.drop(columns=[TARGET[n],*FUTURE,'PageValues'],errors='ignore')
def lexicon(n,t):
    t=clean(n,t)
    c=library(n,t)
    if n=='Adult':
        c['unreported']=('고용 형태 미기재','workclass',['?'],'a')
    if n=='Shoppers':
        c={k:v for k,v in c.items() if v[1] not in ['BounceRates','ExitRates']}
    d=levels(n,t)
    return c,d

def concepts(n,c):
    if n=='Credit':
        def family(k):
            return k[:-1] if k[-1].isdigit() else k
        return {a:[k for k in c if family(k)==a] for a in ['idle','full','roll','late','zero','low','high']}
    return {k:[k] for k in c}

# Separate measurement roles. No membership triples or lists of target groups.
def instruments(n):
    if n=='Adult':
        return ['age','work','edu'],['gain','job','work'],['loss','family']
    if n=='Credit':
        return ['bill6','bill5','bill4','paid6','paid5','paid4'],['paid3','paid2','amount3','amount2'],['bill2','above2']
    return ['time','pages','adminTime','infoTime'],['exit'],['bounce']
def profile(n,t):
    t=clean(n,t)
    c,d=lexicon(n,t)
    x,y,z=instruments(n)
    entries={}
    for tag,keys in concepts(n,c).items():
        label=c[keys[0]][0]
        if len(keys)>1:label=('4~7월 중 ' if tag=='zero' else '4~8월 중 ')+label.split(' ',1)[1]
        yes=np.logical_or.reduce([mask(t[c[k][1]],c[k][2]) for k in keys])
        if min(yes.sum(),len(t)-yes.sum())>=50:
            entries[tag]=[label,round(100*yes.mean(),1)]
    metrics={k:[d[k][0],round(100*mask(t[d[k][1]],d[k][2]).mean(),1)] for k in dict.fromkeys(x+y+z)}
    links={}
    for a in x:
        for b in y:
            if d[a][1]==d[b][1]:continue
            measure=delta(cells(code(t,d,a+'/'+b)))
            if np.isfinite(measure):links[a+'/'+b]=round(100*measure,1)
    return dict(table=n,rows=len(t),markers=entries,measures=metrics,association_points=links)
def enum(keys):return dict(type='string',enum=list(keys))
def object_def(fields):
    return dict(type='object',properties=fields,required=list(fields),additionalProperties=False)
def payload(text,content,fields,stage,limit):
    schema=object_def({'plans':dict(type='array',minItems=3,maxItems=3,items=object_def(fields))})
    return dict(model='openai/gpt-4.1-mini',temperature=.4 if stage=='propose' else 0,seed=1227,max_tokens=limit,
          provider={'require_parameters':True,'max_price':{'prompt':.41,'completion':1.61}},
          response_format=dict(type='json_schema',json_schema=dict(name=stage,strict=True,schema=schema)),
          messages=[dict(role='user',content=text+'\n'+json.dumps(content,ensure_ascii=False,separators=(',',':')))])
S=dict(type='string')
def first(n,g):
    p=profile(n,train(n,g))
    x,y,z=instruments(n)
    fields=dict(situation=S,stakes=S,anchor=enum(p['markers']),relation=enum(p['association_points']),
                direction=enum(['higher','lower']),extra=enum(z),prediction=enum(['higher','lower']),reason=S)
    prompt="""Think of 3 different real-world situations easily overlooked in this table. First describe a social or operational mechanism in natural Korean and who could be poorly served if overlooked. Give a concrete decision, not a label or a list of attributes. No numbers or unverifiable claims as facts. Then choose ONE observable anchor from markers (3 different anchors); leave the context open for statistical validation. Do not require additional membership filters or specific dates. Predict an association change and an extra behavior, relative to this full training table, explaining why. Choose an association not sharing the anchor column. Percentages after labels are observed frequencies. Association X/Y = P(Y|X) minus P(Y|not X) in points. Use exact key meanings. No identities, location assumptions, stereotypes, causal certainty or invented outcomes. Adult is cross-sectional, Credit covers April-August (markers can occur any month), Shoppers one session. Write one short sentence per text field."""
    return payload(prompt,p,fields,'propose',1450)
def save(n,g,tag,req):
    path=packet(n,g,tag+'_input')
    b=json.dumps(req,ensure_ascii=False,separators=(',',':')).encode()
    if path.exists() and packet(n,g,tag).exists():assert path.read_bytes()==b
    else:path.write_bytes(b)
    return len(b)
def answers(n,g,k):return json.loads(packet(n,g,k).read_text())['plans']
if __name__=='__main__':
    for n,g in JOBS:print(n,g,save(n,g,'propose',first(n,g)))
