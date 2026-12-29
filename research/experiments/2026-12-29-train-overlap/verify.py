"""Verify publication tables against prior aggregates, without individual records."""
from pathlib import Path
import numpy as np
import pandas as pd

base=Path(__file__).resolve().parent
old=base.parent/'2026-12-29-joint-mask/results'
idx=['dataset','fold']


def read(name):
    return pd.read_csv(base/'results'/f'{name}.csv')


s=read('folds').set_index(idx).sort_index()
r=read('summary').set_index('dataset').sort_index()
m=read('scenarios')
v=read('sensitivity')
scores=pd.read_csv(old/'scores.csv').set_index(idx).sort_index()
splits=pd.read_csv(old/'splits.csv').set_index(idx).sort_index()
matches=pd.read_csv(old/'match.csv')
assert len(s)==15 and s.index.equals(scores.index) and s.index.equals(splits.index)
for field,previous in [('held','held'),('trait','trait'),('held_hit','two_hit'),('inside','two_inside')]:
    assert (s[field]==scores[previous]).all()
assert s.training.eq(splits.train).all()
assert s.draws.eq(30000).all() and (s.close.gt(0)==s.held_hit.gt(0)).all()
assert len(m)==len(matches)==87
assert len(m.merge(matches,left_on=idx+['condition','draws'],right_on=idx+['condition','generated'],
                   validate='1:1'))==len(m)
for c in ('draws','inside','close','inside_close','features_sparse','joint_sparse','fixed_sparse',
          'sparse_close','sparse_unconfirmed'):
    assert s[c].eq(m.groupby(idx)[c].sum()).all()
    assert (m[c]>=0).all() and (m[c]<=m.draws).all()
    assert r[c].eq(s.groupby(level=0)[c].sum()).all()
assert (m.sparse_close+m.sparse_unconfirmed==m.features_sparse).all()
assert (m.sparse_close<=m.close).all() and (m.inside_close<=m[['inside','close']].min(axis=1)).all()
assert len(v)==15*3*4 and not v.duplicated(idx+['space','k','percentile']).any()
assert v[['two','held','train']].ge(0).all().all() and v[['two','held','train']].le(1).all().all()
for tag in ('features','fixed','joint'):
    group=v[(v.space==tag)&(v.k==30)&(v.percentile==90)].set_index(idx).sort_index()
    assert group.index.equals(s.index)
    np.testing.assert_allclose(group.two,s[tag+'_sparse']/30000,atol=1e-7)
    for col in (tag+'_mixing',tag+'_held_sparse'):
        assert s[col].between(0,1).all()
        np.testing.assert_allclose(r[col],s.groupby(level=0)[col].mean(),atol=1e-7)
assert (s.joint_mixing<s.fixed_mixing).all()
sh=s.loc['Shoppers',3]
assert [sh.features_sparse,sh.close,sh.sparse_close,sh.inside_close]==[22146,948,910,907]
q=m[(m.dataset=='Shoppers')&(m.fold==3)]
assert q.new_visits.sum()==scores.loc['Shoppers',3].two_trait
assert q.loc[q.inside.idxmax(),['inside','close','new_visits']].tolist()==[4611,17,136]
for name in ['Shoppers_example','Credit','Adult','Shoppers']:
    assert (base/'figures'/(name+'.png')).stat().st_size>50000
for name in ['Shoppers_example','Compare_UMAP']:
    assert (base/(name+'.pdf')).read_bytes().startswith(b'%PDF')
print('Checked 15 folds, 87 specifications and 180 density summaries.')
