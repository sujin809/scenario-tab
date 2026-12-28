"""Indexed splits. No outcome of a hidden example is used in the training interface."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from frames import A, REP, h, pilot, rules, b_query, plans, view, Space, SEEDS, RUN
from tables import OUT
HERE=Path(__file__).resolve().parent
R=HERE/'results'
OLD=Path(os.environ['PRIOR_RUN'])
GIVEN='지정 복원'
DISCOVER='자체 제안'
META=pd.read_csv(pilot.FROZEN/'selected.csv')
JOBS=[(n,g,0) for n,g in h.JOBS]+[(r['dataset'],r['fold'],r['rank']) for r in A]
def order(key):
    n,g,j=key
    return (j!=0,REP[n]!=g,g,j,n)
JOBS.sort(key=order)
def dest(key):
    n,g,j=key
    return OUT/n/f'fold{g}'/str(j)
def cards(key):
    n,g,j=key
    side='A' if j else 'B'
    x=META.query('dataset==@n and fold==@g and branch==@side')
    return (x[x['rank']==j] if j else x).sort_values('rank')
def meta(key):
    n,g,j=key
    return dict(task=GIVEN if j else DISCOVER,dataset=n,fold=g,mask_rank=j)
def fit_table(key):
    n,g,j=key
    if not j:return h.train(n,g)
    case=next(k for k in A if (k['dataset'],k['fold'],k['rank'])==key)
    return pilot.split(case)[0]
def specification(key,t,card):
    n,g,j=key
    p=rules(n,g)[card.rank-1]
    assert card.source==p['situation']
    if j:
        query=pilot.split(next(k for k in A if (k['dataset'],k['fold'],k['rank'])==key))[2]
    else:query=b_query(n,t,card.triple)
    p.update(triple=card.triple,scenario=card.condition)
    assert ' · '.join(query[k][0] for k in card.triple.split('+'))==card.condition
    return p,query
def evaluation_base(key):
    n,g,j=key
    if j:
        p=OLD/'a'/n/f'fold{g}_rule{j}'/'type1_77123.pkl'
        return pd.read_pickle(p).iloc[:10000].reset_index(drop=True)
    return pd.read_pickle(OLD/'b'/n/f'fold{g}'/'base.pkl')
