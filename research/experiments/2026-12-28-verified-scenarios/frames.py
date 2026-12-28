"""Frozen conditions. The two branches deliberately fit on different training tables."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import pilot
from discover import h,catalog,rules
from common_split import view
from tables import OUT,Space,SEEDS
from rerun_b import REP,PLANS

HERE=Path(__file__).resolve().parent
R=HERE/'results'
RUN=Path(os.environ['RUN'])
A=pilot.cases()
def plans(n,g):
    return PLANS.query('dataset==@n and fold==@g').sort_values('rank')

def folder(n,g):
    return OUT/n/f'fold{g}'

def a_case(n,g):
    return min([a for a in A if a['dataset']==n and a['fold']==g],key=lambda a:a['rank'])

def b_query(n,train,token):
    c,_=catalog(n,h.clean(n,train))
    c.update(h.lexicon(n,train)[0])
    return {k:c[k] for k in token.split('+')}

def inputs(side,n,g,j):
    if side=='A':
        case=next(a for a in A if (a['dataset'],a['fold'],a['rank'])==(n,g,j))
        train,_,query=pilot.split(case)
        src=pilot.directory(case)
        frames=[pd.read_pickle(src/f'scenario{s}.pkl') for s in SEEDS]
        status=pd.read_csv(src/'complete.csv').status.iloc[0]
        token=case['triple']
        desc=case['condition']
    else:
        a=plans(n,g).set_index('rank').loc[j]
        train=h.train(n,g)
        token=a.triple
        desc=a.condition
        query=b_query(n,train,token)
        frames=[pd.read_pickle(folder(n,g)/'B'/f'{s}_part{j}.pkl') for s in SEEDS]
        status=a.status
    p=rules(n,g)[j-1]
    p.update(triple=token,scenario=desc)
    return train,query,frames,status,p

def figures(n):
    g=REP[n]
    case=a_case(n,g)
    tr_a,hid_a,_=pilot.split(case)
    tr_b=h.train(n,g)
    hid_b=pd.read_pickle(h.SRC/n/f'hidden{g}.pkl')
    a=pilot.directory(case)
    b=folder(n,g)
    t1a=pd.read_pickle(a/'type1_77123.pkl').iloc[:10000].reset_index(drop=True)
    t1b=pd.read_pickle(b/'base.pkl')
    def sample(root,template):
        data=pd.concat([pd.read_pickle(root/template.format(s)) for s in SEEDS],ignore_index=True)
        return data.sample(5000,random_state=1227).reset_index(drop=True)
    return tr_a,hid_a,t1a,sample(a,'scenario{}.pkl'),tr_b,hid_b,t1b,sample(b/'B','{}_1.pkl')
