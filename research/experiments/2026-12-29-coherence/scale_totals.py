"""Summarize matched generation budgets without allowing one real case two votes."""
from pathlib import Path
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent/'results'
key=['dataset','fold','draws']
K=['dataset','draws']
def table(name):return pd.read_csv(R/f'{name}.csv')

d=table('breadth')
s=table('profiles')
m=table('map_reach')
cells=table('attribute_space')
assert len(d)==len(cells)==45 and len(m)==30 and len(s)==15
assert not d.duplicated(key).any()
assert s.share.gt(.5).all() and (s.share>s.outside).all()
assert s.single_self_employed_men_30s.sum()==192
for _,r in d.groupby(key[:2]):
    assert r.draws.tolist()==[30000,60000,90000]
    assert r.covered.is_monotonic_increasing and r.named_covered.is_monotonic_increasing
    assert r.extension.is_monotonic_increasing
    assert r.added.sum()==r.covered.iloc[-1]
assert (d.named_covered<=d.named_real).all() and (d.extension<=d.boundary).all()
assert (m.near==m.both+m.only_map).all()
x=d.merge(m,on=key+['held'],validate='1:1')
assert len(x)==30 and (x.actual==x.covered).all()
y=d.query('draws==30000').merge(table('comparison'),on=['dataset','fold','held','only'],validate='1:1')
assert len(y)==15 and (y.two_hit==y.covered).all()
np.testing.assert_allclose(y.mixing_x,y.mixing_y)
p=table('increase')
assert len(p)==180 and p.generated.sum()==900000 and p[['invalid','copies']].eq(0).all().all()
assert p.groupby(['dataset','fold','block']).generated.sum().eq(30000).all()
b=d.groupby(K)[['held','covered','only','named_real','named_generated','named_covered','boundary','extension','unique','eligible']].sum()
b['coverage']=b.covered/b.held
b['named_rate']=b.named_covered/b.named_real
b['mean_mixing']=d.groupby(K).mixing.mean()
b['fixed_map_hits']=m.groupby(K).near.sum()
b['fixed_map_fraction']=b.fixed_map_hits/b.held
b['same_cells']=cells.groupby(K).covered_cells.sum()
b['held_cells']=cells.groupby(K).cells.sum()
b['new_cells']=cells.groupby(K).new_hits.sum()
b['missing_cells']=cells.groupby(K).absent_cells.sum()
b['mean_mass_overlap']=cells.groupby(K).mass_overlap.mean()
b['recognition']=cells.groupby(K).recognition.mean()
b.to_csv(R/'volume_summary.csv')
print(b.round(4).to_string())
