"""Check the aggregate results without original rows or any private cache."""
from pathlib import Path
import re
import pandas as pd
import numpy as np

here=Path(__file__).resolve().parent
results=here/'results'
def read(name):
    return pd.read_csv(results/f'{name}.csv')

a=read('regions')
assert len(a)==15 and not a.duplicated(['dataset','region']).any()
assert (a.used_in_training+a.held==a.real).all()
assert (a.reached_only_by_type2==a.reached_by_type2-a.reached_by_both).all()
assert (a.reached_by_type1+a.reached_only_by_type2<=a.held).all()
totals=a.groupby('dataset').sum(numeric_only=True)
prior=pd.read_csv(here.parent/'2026-12-28-observed/results/examples.csv').set_index('dataset').sort_index()
for key,col in [('used_in_training','train'),('held','hidden'),('generated_type1','per_type'),
                ('generated_type2','per_type'),('reached_by_type1','type1'),('reached_by_type2','type2'),
                ('reached_by_both','both'),('reached_only_by_type2','type2_only')]:
    assert (totals[key]==prior[col]).all()
d=read('paired')
assert len(d)==30 and d.total_variation.between(0,1).all() and d.per_type.eq(9000).all()
assert (d.groupby(['dataset','held_group']).size()==2).all()
s=d.pivot_table(values='total_variation',index='dataset',columns='map')
np.testing.assert_allclose(s,read('summary').set_index('dataset')[s.columns])
p=read('features')
assert len(p)==30 and p.groupby(['dataset','layout']).size().eq(5).all()
np.testing.assert_allclose(p.group_pct,100*p.group_matches/p.group_size,atol=.0001)
np.testing.assert_allclose(p.all_pct,100*p.all_matches/p.all_rows,atol=.0001)
np.testing.assert_allclose(p.other_pct,100*(p.all_matches-p.group_matches)/(p.all_rows-p.group_size),atol=.0001)
assert (p.group_pct>p.all_pct).all()
j=a.merge(p.query('layout=="joint"'),on=['dataset','region'],validate='one_to_one')
j=j.merge(read('generated_features'),on=['dataset','region'],validate='one_to_one')
assert len(j)==15 and (j.feature==j.common_feature).all()
assert (j.real==j.group_size).all() and (j.real_matches==j.group_matches).all()
for kind,field in [('real','real'),('type1','generated_type1'),('type2','generated_type2')]:
    assert (j[field]==j[kind+'_rows']).all()
    np.testing.assert_allclose(j[kind+'_pct'],100*j[kind+'_matches']/j[field],atol=.00001)
for name,pages in [('Shared_regions',3),('Locations',1),('Profiles',1)]:
    assert len(re.findall(rb'/Type\s*/Page\b',(here/f'{name}.pdf').read_bytes()))==pages
for name in ['Credit','Adult','Shoppers','Overview','Features']:
    assert (here/'figures'/f'{name}.png').read_bytes().startswith(b'\x89PNG')
print('Original coverage totals, both maps, 30 descriptions, 15 comparisons, 5 PDF pages and 5 PNGs verified.')
