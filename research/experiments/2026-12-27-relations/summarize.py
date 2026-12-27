"""Aggregate the locked fold-level checks, with no generation inputs."""
import os,time
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path(os.environ['OUT'])
BASE=Path(__file__).resolve().parent
LAST=BASE.parent/'2026-12-27-conditional-groups'
RES=BASE/'results'
ids=['dataset','fold']
def collect(tag):
    data=[]
    for n in ['Adult','Credit','Shoppers']:
        for i in range(5):
            path=OUT/n/f'fold{i}'/(tag+'.csv')
            if path.exists() and path.stat().st_size>5:data.append(pd.read_csv(path))
    t=pd.concat(data,ignore_index=True)
    t.to_csv(RES/(tag+'.csv'),index=False)
    return t
def wide(df,keys,fields,base,tag):
    p=df.pivot(index=keys,columns='arm',values=fields)
    p.columns=[a+'_'+b for b,a in p.columns]
    p=p.reset_index()
    x=base.merge(p,on=keys,validate='one_to_one',how='left')
    x.to_csv(RES/(tag+'.csv'),index=False)
    return x
def scores():
    data=collect('scores')
    for tag in ['cases','duplicates','gen']:collect(tag)
    keys=ids+['group','training','held']
    m=data.groupby(keys+['arm'],as_index=False).mean(numeric_only=True)
    p=wide(m,keys,['coverage','precision','pair','unique','distinct_rows'],m[keys].drop_duplicates(),'primary')
    prior=pd.read_csv(LAST/'results'/'primary.csv')
    check=p.merge(prior,on=ids)
    for k in ['coverage','precision']:
        np.testing.assert_allclose(check['previous_'+k],check[k],atol=1e-10)
        np.testing.assert_allclose(check['basic_'+k+'_x'],check['basic_'+k+'_y'],atol=1e-10)
    b=collect('equal')
    w=b.groupby(ids+['rank','arm'],as_index=False).mean(numeric_only=True)
    e=collect('effects')
    r=e[e['mode']=='test'].copy()
    r['variable_outcome']=r.hidden_y0.add(r.hidden_y1).between(1,r.held_hits-1)
    r['replicated']=(r.half_a>0)&(r.half_b>0)
    k=ids+['rank']
    r=r.merge(w.query('arm=="ours"')[k+['equal_n']],on=k,how='left')
    r=wide(w,k,['coverage','pair','equal_coverage','equal_pair'],r,'relationships')
    print(p.groupby('dataset')[['basic_coverage','previous_coverage','matched_coverage','ours_coverage','ours_precision','ours_unique','basic_pair','ours_pair']].mean().round(5).to_string())
    print(p[['basic_coverage','previous_coverage','matched_coverage','ours_coverage','ours_precision','ours_unique']].mean().round(5))
    a=r.query('train_hits==0')
    print(a[['dataset','scenario','held_hits','reference_hits','sufficient','correct','comparable','real','matched','generated','ours_coverage','matched_coverage']].round(4).to_string(index=False))
    print(a[['ours_coverage','matched_coverage','ours_equal_coverage','matched_equal_coverage','ours_equal_pair','matched_equal_pair']].mean())
    print(e.query('mode=="test" and comparable').groupby('dataset')[['abs_matched','abs_generated','abs_rebalanced']].mean())
def tasks():
    v=collect('utility')
    collect('utility_seeds')
    j=v.query('arm=="Type 2"').drop(columns='arm').copy()
    for arm,key in [('실측만','real'),('실측 재추출','repeat'),('Type 1','basic'),('조건 일치 재추출','matched')]:
        u=v[v.arm==arm][ids+['scope','hits','auc','average_precision']]
        j=j.merge(u.rename(columns={k:key+'_'+k for k in ['hits','auc','average_precision']}),on=ids+['scope'],validate='one_to_one')
    j['won']=j.hits>j[['real_hits','basic_hits','matched_hits','repeat_hits']].max(axis=1)
    j.to_csv(RES/'utility_primary.csv',index=False)
    q=j.query("scope=='집단별'")
    print(q.groupby('dataset')[['real_hits','repeat_hits','basic_hits','matched_hits','hits','won']].mean())
    print(q[['group','task','real_hits','repeat_hits','basic_hits','matched_hits','hits','type1_lo','type1_hi','add_min','won']].to_string(index=False))
if __name__=='__main__':
    import sys
    if 'tasks' not in sys.argv:scores()
    if 'scores' not in sys.argv:tasks()
