"""Check public totals without either raw tables or the original projection."""
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
keys=['dataset','fold']


def read(stem):
    return pd.read_csv(root/'results'/(stem+'.csv'))


a=read('splits')
s=read('scores')
g=read('summary').set_index('dataset')
q=read('plans')
p=read('pilot')
t=read('observed')
m=read('match')
c=read('condition_counts')
prior=pd.read_csv(root.parent/'2026-12-29-joint-regions/results/features.csv').query("layout=='joint'")
prior=prior.set_index(['dataset','region']).sort_index()
assert len(a)==len(s)==len(prior)==15
assert a.groupby('dataset').held.sum().to_dict()==dict(Credit=30000,Adult=48842,Shoppers=12330)
assert a.groupby('dataset').fold.nunique().eq(5).all()
assert (a.train+a.held+a.dropped==a.total).all() and a.intersection.eq(0).all()
joined=a.merge(s,on=keys+['trait','held'],validate='1:1')
assert len(joined)==15
check=joined.set_index(['dataset','region']).sort_index()
assert check.index.equals(prior.index)
assert (check.held==prior.group_size).all() and (check.trait==prior.common_feature).all()
assert (check.actual_trait==prior.group_matches).all()
assert (s.one_hit+s.two_hit-s.both+s.both_missed==s.held).all()
assert (s.two_hit-s.both==s['only']).all()
assert (s.both<=s.one_hit).all() and (s.direct<=s.matched).all()
assert (s.direct<=s.two_hit).all() and (s.direct_only<=s['only']).all()
assert (s.direct_only<=s.direct).all() and (s.only_map<=s.two_near).all()
assert (s.only_same_trait<=s.two_same_trait).all() and (s.only_same_trait<=s['only']).all()
for prefix in ['one_','two_']:
    z=s.filter(regex='^'+prefix).rename(columns=lambda k:k[len(prefix):])
    assert (z['hit']<=s.held).all() and (z.near<=s.held).all()
    assert (z.map_and_hit<=z[['hit','near']].min(axis=1)).all()
    assert (z.same_trait<=z['hit']).all() and (z.same_trait<=s.actual_trait).all()
    assert (z.inside_trait<=z[['inside','trait']].min(axis=1)).all()
    assert z.inside.between(0,30000).all() and z.unique.between(1,30000).all()
assert s.copies.eq(0).all() and (q[['copies','invalid','train_hits']]==0).all().all()
assert q[['structural','independent']].all().all() and q.decision.eq('보류').all()
assert q[['pair_a','pair_b','pair_c']].ge(10).all().all()
assert q.groupby(keys).size().between(1,6).all()
assert (p.selected==(p.generated>=200)).all()
assert t.training_rows.ge(20).all() and t.groupby(keys).size().eq(4).all()
for v in (q,t,m):
    assert len(v.groupby(keys))==15 and v.groupby(keys).generated.sum().eq(30000).all()
pd.testing.assert_series_equal(a.set_index(keys).train.sort_index(),t.groupby(keys).training_rows.sum(),check_names=False)
ids=keys+['condition']
for v in (q,c,p[p.selected]):
    assert len(v)==len(m)==len(m.merge(v,on=ids,validate='1:1'))
assert len(q.merge(m,on=ids+['generated']))==len(m)
assert (m['only']<=m.direct).all() and (m.direct<=m.hidden_matches).all()
mc=m.merge(c,on=ids)
assert (mc.type2_matches>=mc.generated).all()
r=s.set_index(keys).sort_index()
assert (r.scenarios==m.groupby(keys).size()).all()
assert (r.conditions_found==m[m.hidden_matches>0].groupby(keys).size().reindex(r.index,fill_value=0)).all()
for actual,col in [('matched','hidden_matches'),('direct','direct'),('direct_only','only')]:
    assert (r[actual]<=m.groupby(keys)[col].sum()).all()
    assert (r[actual]>=m.groupby(keys)[col].max()).all()
pd.testing.assert_frame_equal(g,s.drop(columns=['fold','trait','remaining_trait']).groupby('dataset').sum())
for name in g.index:
    for suffix in ('.png','_detail.png','_Type2.png'):
        assert (root/'figures'/(name+suffix)).stat().st_size>50000
for name in ('Coverage','Masked_UMAP','Type2_UMAP','Type2_by_group'):
    assert (root/(name+'.pdf')).read_bytes().startswith(b'%PDF-')
print('Verified', len(s), 'folds,',len(q),'specifications,',int(q.generated.sum()),'draws per method.')
