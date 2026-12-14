import numpy as np
import pandas as pd
from study_data import h, out, s, t
from replay import bad
audit = []
for file in sorted(out.glob('*.csv')):
    if not file.name.startswith(('Sonnet_', 'Scenario_', 'Reference_', 'Age_')):
        continue
    d = pd.read_csv(file)
    assert len(d) == 10000 and list(d) == s.cols and (not d.isnull().any().any())
    X = np.stack([s.bin_codes(c, d[c].values) if c in s.num else pd.Categorical(d[c], categories=s.cats[c]).codes for c in s.cols], axis=1)
    assert np.min(X) >= 0 and bad(X).sum() == 0
    tag = 'hide_5' if 'hide_5' in file.name else 'hide_9'
    obs = t.raw.loc[~next((x['hit'] for x in h if x['id'] == tag))]
    tar = d.age.between(42, 45) & (d.relationship == 'Husband')
    if tag == 'hide_5':
        tar = d.age.between(34, 45) & (d.relationship == 'Wife') & (d['marital-status'] == 'Married-civ-spouse')
    if 'Age_' in file.name:
        obs = t.raw[t.raw.age <= 60]
        tar = d.age.between(61, 75)
    expected = {'Reference_1000': 1000, 'Reference_482': 482, 'Age_61_75': 666, 'Sonnet_hide_5': 323, 'Sonnet_hide_9': 482, 'Scenario_10pct': 1000}
    assert tar.sum() == expected[file.stem]
    matches = len(d.merge(obs.drop_duplicates(), on=s.cols))
    audit.append(dict(
        table=file.name,
        n=len(d),
        target_n=tar.sum(),
        high_income_target=(d.loc[tar, 'income'] == '>50K').mean(),
        rule_errors=int(bad(X).sum()),
        duplicate_rows=d.duplicated().sum(),
        exact_match_visible=matches
    ))
assert {r['table'] for r in audit} == {f'{stem}.csv' for stem in expected}
z = pd.DataFrame(audit)
z.to_csv(out / 'check.csv', index=False)
print(z.to_string(index=False))
