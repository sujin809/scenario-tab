"""Check aggregate denominators, projection identity and reported counts without private data."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE/'results'
keys = ['dataset','fold']
total = {'Credit':30000, 'Adult':48842, 'Shoppers':12330}
splits = pd.read_csv(HERE.parent/'2026-12-29-joint-mask/results/splits.csv')
m = pd.read_csv(R/'joint_90000.csv')
t = pd.read_csv(R/'breadth.csv')
fixed = pd.read_csv(R/'map_reach.csv')
base = pd.read_csv(R/'plans.csv')
extra = pd.read_csv(R/'increase.csv')
assert m.draws.eq(90000).all() and m.draws.sum() == 1350000
assert len(m) == 15 and m.groupby('dataset').fold.nunique().eq(5).all()
assert m[['held','train','draws','near','actual','both','map_only','features_only','neither']].ge(0).all().all()
assert m.held.sum() == 91172 and m.actual.sum() == 11678
assert m.held.eq(m.both+m.map_only+m.features_only+m.neither).all()
assert m.near.eq(m.both+m.map_only).all() and m.actual.eq(m.both+m.features_only).all()
assert m.near.le(m.near_without_vote).all() and m.near_without_vote.le(m.held).all()
assert m.held_region_draws.between(0,90000).all()
np.testing.assert_allclose(m.near/m.held,m.map_rate)
np.testing.assert_allclose(m.actual/m.held,m.recovery)
assert set(m.dataset) == set(total)
for n, f in m.groupby('dataset'):
    assert f.held.sum() == total[n] and f.real.eq(total[n]).all()
    assert f.total_points.eq(total[n]+450000).all() and (f.fit_distinct<=f.total_points).all()
    assert (f.xmin < f.xmax).all() and (f.ymin < f.ymax).all()
    assert f.real_xy_sha256.str.fullmatch('[a-f0-9]{64}').all()
    assert f[['real_xy_sha256','xmin','xmax','ymin','ymax','fit_distinct']].nunique().eq(1).all()
    np.testing.assert_allclose((f.xmax-f.xmin)/(f.ymax-f.ymin),1.52)
assert len(m.merge(splits,on=keys+['held','train'],validate='1:1')) == 15
assert len(m.merge(t,on=keys+['draws','held','profile'],validate='1:1').query('actual==covered')) == 15
assert len(m.merge(fixed,on=keys+['draws','held','actual'],validate='1:1')) == 15
for block in [2,3]:
    same = extra[extra.block.eq(block)].merge(base,on=keys+['condition','generated'],validate='1:1')
    assert len(same) == 90 and same.generated.sum() == 450000
for df in [base,extra]:
    assert df[['copies','invalid']].eq(0).all().all()
assert len(t) == 45 and t.groupby(keys).draws.nunique().eq(3).all()
s = m.groupby('dataset')[['held','near','actual','both','map_only','features_only']].sum()
print(s.assign(map_rate=s.near/s.held, recovery=s.actual/s.held).round(5).to_string())
print('Verified 3 shared coordinate sets, 15 masks, 1,350,000 Type 2 rows and 91,172 held rows.')
