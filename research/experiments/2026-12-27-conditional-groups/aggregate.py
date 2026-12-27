"""Publish aggregates, never customer rows, row-level classifications or fitted objects."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RES=HERE/'results'
LAST=HERE.parent/'2026-12-27-interaction'/'results'
OUT=Path(os.environ['OUT'])
NAMES=['Adult','Credit','Shoppers']
ids=['dataset','fold']
def read(field):return pd.read_csv(RES/(field+'.csv'))
def save(data,field):data.to_csv(RES/(field+'.csv'),index=False)
def gather(field):
    t=pd.concat([pd.read_csv(OUT/n/f'fold{g}/{field}.csv') for n in NAMES for g in range(5)],ignore_index=True)
    save(t,field)
    return t
def wide(main,t,cols,arms,keys=ids):
    for label,prefix in arms:
        d=t[t.arm==label][keys+cols].rename(columns={k:prefix+k for k in cols})
        main=main.merge(d,on=keys,validate='one_to_one')
    return main
def collect():
    gather('mix')
    gather('gen')
    scores=gather('scores')
    checks=gather('checks')
    fair=gather('fair')
    summary=scores.groupby(ids+['group','rank','scenario','held','held_hits','arm'],sort=False).mean(numeric_only=True).reset_index().drop(columns='seed')
    save(summary,'means')
    first=summary.query("rank==1")
    means=first[first.arm=='Type 2'].drop(columns=['arm','rank']).copy()
    arms=[('Type 1','basic_'),('조건 일치 재추출','resample_')]
    means=wide(means,first,['coverage','precision','hit','unique','distance','pair','single','target_hits','target_coverage','target_precision','target_pair'],arms)
    s=read('support').query("rank==1")
    means=means.merge(s[ids+['training','train_hits','basic_hits','reference_hits','reference_unique']],on=ids,validate='one_to_one')
    prev=pd.read_csv(LAST/'primary.csv')
    means=means.merge(prev[ids+['coverage','precision','baseline_coverage','baseline_precision','scenario']].add_prefix('last_').rename(columns={'last_'+k:k for k in ids}),on=ids,validate='one_to_one')
    for k in ['coverage','precision']:np.testing.assert_allclose(means['basic_'+k],means['last_baseline_'+k],atol=1e-12)
    equal=fair.groupby(ids+['arm']).mean(numeric_only=True).reset_index()
    means=wide(means,equal,['n','target_hits','target_coverage','target_precision','target_pair','target_single','unique'],
               [('Type 2','equal_'),('조건 일치 비복원','equal_basic_')])
    agg=checks.groupby(ids+['rank','group','scenario','check','forecast','arm','held_hits'],sort=False).mean(numeric_only=True).reset_index().drop(columns='seed')
    save(agg,'forecast')
    c=agg.query('rank==1').groupby(ids+['arm'])[['forecast_correct','absolute_error','generated_direction']].mean().reset_index()
    means=wide(means,c,['forecast_correct','absolute_error','generated_direction'],[('Type 2',''),('조건 일치 재추출','resample_')])
    reach=read('reach').groupby(ids).mean(numeric_only=True).reset_index()
    means=means.merge(reach.drop(columns=['seed','held_hits']),on=ids,validate='one_to_one')
    np.testing.assert_allclose(means.target_hits.fillna(0),means.hits,atol=1e-10)
    means['status']=np.select([means.train_hits>0,means.held_hits==0,(means.reference_hits+means.basic_hits)>0],
                              ['학습에서 관측','학습과 가린 실측 모두 미관측','학습에서 미관측 · 기본 생성 가능'],default='학습과 기본 생성 표본 모두 미관측')
    save(means,'primary')
    print(means.groupby('dataset')[['coverage','last_coverage','basic_coverage','resample_coverage','precision','unique','pair']].mean())
def tasks():
    data=gather('utility')
    gather('utility_seeds')
    t=data.query('rank==1')
    u=t[t.arm=='Type 2'].copy().drop(columns='arm')
    u=wide(u,t,['hits','auc','average_precision'],[('실측만','real_'),('실측 재추출','repeat_'),('Type 1','basic_'),('조건 일치 재추출','matched_')],ids+['scope'])
    u['win']=u.hits>u[['real_hits','repeat_hits','basic_hits']].max(axis=1)
    u['win_all']=u.win&(u.hits>u.matched_hits)
    save(u,'utility_primary')
    print(u.groupby(['scope','dataset'])[['real_hits','repeat_hits','basic_hits','matched_hits','hits','win']].mean())
if __name__=='__main__':
    import sys
    if 'tasks' not in sys.argv:collect()
    if 'metrics' not in sys.argv:tasks()
