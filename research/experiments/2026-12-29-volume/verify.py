"""Check the published aggregate results, without requiring private tables or UMAP."""
from pathlib import Path
import re

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
FOLD = ['dataset', 'fold']
INDEX = [*FOLD, 'per_type']
SIZES = {'Credit': 30000, 'Adult': 48842, 'Shoppers': 12330}


def read(name, index):
    data = pd.read_csv(RESULTS / (name + '.csv')).set_index(index, verify_integrity=True)
    assert not data.isna().any().any()
    return data.sort_index()


df = read('coverage', INDEX)
assert set(df.index) == {(n, f, b) for n in SIZES for f in range(5)
                         for b in [3000, 9000, 18000, 30000]}
old = pd.read_csv(HERE.parent/'2026-12-28-observed/results/folds.csv').set_index(FOLD).sort_index()
nine = df.xs(9000, level='per_type')
full = df.xs(30000, level='per_type')
columns = old.columns.intersection(nine.columns)
pd.testing.assert_frame_equal(nine[columns], old[columns])
assert (df.select_dtypes('number') >= 0).all().all()
assert (df.type1 == df.type1_only + df.both).all()
assert (df.type2 == df.type2_only + df.both).all()
assert (df.union == df.type1 + df.type2_only).all()
assert (df.hidden == df.union + df.neither).all()
assert (df.matched_reached <= df[['matched','type2']].min(axis=1)).all()
assert (nine.type2_only == nine.type2_beyond_type1_9k).all()
assert (full.type2_beyond_both_9k == full.type2_beyond_type1_9k - nine.type2_only).all()
assert (full.type2_beyond_type2_9k == full.type2 - nine.type2).all()
for field in ['type1', 'type2', 'union', 'both', 'matched_reached', 'type2_beyond_type1_9k']:
    assert df[field].groupby(level=FOLD).diff().dropna().ge(0).all()
totals = read('totals', ['dataset','per_type'])
pd.testing.assert_frame_equal(totals, df.groupby(level=['dataset','per_type']).sum(numeric_only=True))
assert totals.groupby(level='dataset').hidden.first().to_dict() == SIZES
assert totals.groupby(level='dataset').hidden.nunique().eq(1).all()
budget = read('budget', FOLD)
assert (budget.initial == nine.type1).all() and (budget.type1_total == full.type1).all()
assert (budget.initial + budget.type1_extra == budget.type1_total).all()
assert (budget.initial + budget.type2_extra == budget.mixed_total).all()
assert (budget.type2_extra <= full.type2_beyond_type1_9k).all()
stability = read('repeat', FOLD)
assert (stability.full30 == full.type2).all()
assert nine.type2.between(stability.min9, stability.max9).all()
assert stability.mean9.between(stability.min9, stability.max9).all()
assert (stability.full30 >= stability.max9).all()
proj = read('projection', INDEX)
assert (proj.hidden == df.hidden).all()
for arm in ['type1', 'type2']:
    assert proj['projected_'+arm].between(0, proj.index.get_level_values('per_type')).all()
    assert proj['near_'+arm].between(0, df.hidden).all()
assert proj.near_type2_only.between(0, proj.near_type2).all()
cases = read('examples', [*FOLD,'subset'])
assert cases.matching.between(0, cases.rows).all()
assert (cases.xs('hidden', level='subset').rows == full.hidden.loc[cases.xs('hidden', level='subset').index]).all()
for mode in ('9000', '30000', 'shared'):
    for name in SIZES:
        assert (HERE/'figures'/f'{name}_{mode}.png').read_bytes().startswith(b'\x89PNG')
assert (HERE/'figures/Shoppers_weekend.png').read_bytes().startswith(b'\x89PNG')
for pdf, pages in [('Cluster_zoom', 15), ('Only_Type2_9000', 3), ('Only_Type2_30000', 3),
                   ('Only_Type2_shared', 3)]:
    stream = (HERE / (pdf+'.pdf')).read_bytes()
    assert stream.startswith(b'%PDF') and len(re.findall(rb'/Type\s*/Page\b', stream)) == pages
print('Verified 15 folds, four budgets, original counts, overlap, projection, 10 PNGs and 24 PDF pages.')
