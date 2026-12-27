"""Make tables for publication. Only group-level measures leave the scratch directory."""
from prepare import RES,OUT,NAMES,OLD
import pandas as pd
import numpy as np
import sys

def gather(key):
    z=pd.concat([pd.read_csv(OUT/n/f'fold{g}/{key}.csv') for n in NAMES for g in range(5)],ignore_index=True)
    z.to_csv(RES/f'{key}.csv',index=False)
    return z

ids=['dataset','fold']
if 'utility' in sys.argv:
    u=gather('utility')
    gather('utility_seeds')
    main=u.query("arm=='Type 2 사전 1순위'").copy()
    for k,arm in [('real','실측만'),('resample','실측 복원추출 추가'),('type1','Type 1 추가'),('old','이전 방식 1순위')]:
        main=main.merge(u[u.arm==arm][ids+['scope','hits','auc']].rename(columns={'hits':k,'auc':k+'_auc'}),on=ids+['scope'],validate='one_to_one')
    main['win']=main.hits>main[['real','resample','type1']].max(axis=1)
    main.to_csv(RES/'utility_primary.csv',index=False)
    print(main.groupby(['scope','dataset'])[['real','resample','type1','old','hits','win']].mean())
    sys.exit()
plans=gather('scenarios')
edits=gather('gen')
cases=gather('recovery')
matched=gather('matched')
keys=['dataset','fold','group','training','held','rank','scenario','arm','forecast','forecast_correct']
stats=cases.groupby(keys,sort=False,dropna=False).mean(numeric_only=True).drop(columns='seed').reset_index()
stats.to_csv(RES/'means.csv',index=False)
assert len(stats)==90
base=stats.query("rank==1 and arm=='Type 1'").copy()
new=stats.query("rank==1 and arm=='Type 2'").copy()
old=pd.read_csv(OLD/'results'/'means.csv').query("rank==1 and arm=='Type 2'").copy()
orig=pd.read_csv(OLD/'results'/'means.csv').query("rank==1 and arm=='Type 1'").copy()
for k in ['coverage','precision','distance','unique']:
    np.testing.assert_allclose(base[k],orig[k],atol=1e-12)
for frame,label in [(base,'baseline'),(old,'previous')]:
    cols=['coverage','precision','unique','distance']
    if label=='baseline':cols+=['event','count','focused','pair_tvd','single_tvd','target_close','conditional_tvd']
    new=new.merge(frame[ids+cols].rename(columns={k:label+'_'+k for k in cols}),on=ids,validate='one_to_one')
for arm,label in [('Type 1','baseline_'),('Type 2','')]:
    d=matched[(matched.arm==arm)&(matched['rank']==1)].groupby(ids)[['matched','coverage','precision']].mean()
    new=new.merge(d.rename(columns={k:label+'matched_'+k for k in d}),on=ids,validate='one_to_one')
new['improved']=new.coverage>new.baseline_coverage+1.e-12
new['net']=new.gained-new.lost
new['gap_to_hidden_change']=(new.event-new.held_event).abs()-(new.baseline_event-new.held_event).abs()
new.to_csv(RES/'primary.csv',index=False)
print(new.groupby('dataset')[['baseline_coverage','previous_coverage','coverage','baseline_precision','previous_precision','precision','baseline_pair_tvd','pair_tvd','unique','improved']].mean().to_string())
print(new[['group','scenario','train_count','held_count','baseline_count','count','gained','lost','gained_from_target','net']].round(1).to_string(index=False))
