"""Only train X enters the profile. No candidate groups, target or hidden statistics."""
from pathlib import Path
import os,json
import numpy as np
import pandas as pd
from tables import OUT,NAMES,TARGET,SEEDS,N
from scenarios import FUTURE, mask
from propose import library,states
from proposal import levels,code,cells,delta

BASE=Path(__file__).resolve().parent
RES=BASE/'results'
SRC=Path(os.environ['SRC'])
JOBS=[(n,g) for n in NAMES for g in range(5)]
def train(n,g):
    return pd.read_pickle(SRC/n/f'train{g}.pkl')
def packet(n,g,s):
    return BASE/'plans'/f'{n}_{g}.{s}.json'

def lexicon(n,t):
    clean=t.drop(columns=[TARGET[n],'PageValues',*FUTURE],errors='ignore')
    c=library(n,clean)
    d=levels(n,clean)
    if n=='Credit':
        # Explicit calendar dates rather than the reverse order in the source file.
        c={k[:-1]+'_'+str(10-int(k[-1])) if k[-1].isdigit() else k:v for k,v in c.items()}
        c={k:v for k,v in c.items() if not k.startswith('positive')}
        d={k[:-1]+'_'+str(10-int(k[-1])) if k[-1].isdigit() else k:v for k,v in d.items()}
    if n=='Adult':
        c.pop('low'); c.pop('high')
        c['unreported']=('고용 형태 미기재','workclass',['?'],'a')
        d.pop('spouse')
        d['younger']=('연령 30세 미만','age',-30)
    if n=='Shoppers':
        c={k:v for k,v in c.items() if k not in ('high_exit','bounce','nobounce')}
        d['many']=('상품 페이지 수 상위 25% 초과','ProductRelated',float(clean.ProductRelated.quantile(.75)))
    def valid(v):
        m=mask(clean[v[1]],v[2]).sum()
        return min(m,len(clean)-m)>=40
    return ({k:v for k,v in c.items() if valid(v)}, {k:v for k,v in d.items() if valid(v)})
def profile(n,t):
    t=t.drop(columns=[TARGET[n],'PageValues',*FUTURE],errors='ignore')
    c,d=lexicon(n,t)
    def pack(v):
        x=np.column_stack([mask(t[col],cut) for _,col,cut,*_ in v.values()]).astype(np.int64)
        h=x.T@x
        return [[k,entry[0],entry[1],int(h[i,i]),h[i,:i].tolist()] for i,(k,entry) in enumerate(v.items())]
    return dict(table=n,N=len(t),attributes=pack(c),behaviors=pack(d))

def request(p):
    prompt="""Develop 3 distinct, realistic hypotheses about potentially MISSING populations using the social or operational setting and the observable evidence. This is an open inference task. Invent the explanations and the actual membership definitions. Seek plausible gaps (rare yet supported pairs, contrasts or atypical transitions). Prioritize a mechanism explaining who could be overlooked and why it matters. Do not simply restate frequent segments. Do not assert absence, motives or causes as facts.
Rows of each profile are [key, meaning, column, count, joint counts with earlier keys in this list in order]. For each hypothesis choose 3 attributes a,b,c simultaneously true from THREE DIFFERENT columns. Avoid logically incompatible or impossible states. Prefer all pairs with some joint support. Pick THREE behaviors x,y,z also from DIFFERENT columns, NONE used for membership. State how the association D=P(y|x)-P(y|not x) should change within this group vs the training population (direction). Predict an independent change in the proportion of z vs training (check), not used to fit. For Credit respect calendar order (suffix month 4-8), x before y. Adult is cross sectional; Shoppers one session (no future visits); Credit payment status and bill are distinct. Cite an actual marginal or pair count. Give short Korean text for each explanation including a possible alternative. Avoid country assumptions, personal identifiers and outcomes. Return only structured proposals.
"""
    a=dict(type='string',enum=[v[0] for v in p['attributes']])
    b=dict(type='string',enum=[v[0] for v in p['behaviors']])
    s=dict(type='string')
    u=dict(type='string',enum=['higher','lower'])
    fields=dict(situation_ko=s,why_it_matters_ko=s,evidence_ko=s,a=a,b=a,c=a,x=b,y=b,direction=u,z=b,check=u,reason_ko=s,alternative_ko=s)
    def obj(d):return dict(type='object',properties=d,required=list(d),additionalProperties=False)
    schema=obj(dict(plans=dict(type='array',items=obj(fields),minItems=3,maxItems=3)))
    return dict(model='openai/gpt-4.1-mini',temperature=.4,max_tokens=2300,seed=1227,
                provider={'require_parameters':True,'max_price':{'prompt':.41,'completion':1.61}},
                response_format=dict(type='json_schema',json_schema=dict(name='hypotheses',strict=True,schema=schema)),
                messages=[dict(role='user',content=prompt+json.dumps(p,ensure_ascii=False,separators=(',',':')))])
def body(n,g):
    return json.dumps(request(profile(n,train(n,g))),ensure_ascii=False,separators=(',',':')).encode()
def plans(n,g):
    return json.loads(packet(n,g,'output').read_text())['plans']
if __name__=='__main__':
    for n,g in JOBS:
        data=body(n,g)
        f=packet(n,g,'input')
        if f.exists():assert f.read_bytes()==data
        else:f.write_bytes(data)
        print(n,g,len(data))
