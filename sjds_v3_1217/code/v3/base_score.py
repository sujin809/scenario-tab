"""Pair TVD / C2ST of retrained baselines, as in sjds_archive/pilot/v2/eval.py. python -m v3.base_score adult default shoppers"""
import sys, json, itertools as it
from pathlib import Path
import numpy as np, pandas as pd
from sjds.evaluate import c2st
from sjds.common import Discretizer
rows = []
for name in sys.argv[1:]:
    if name == 'shoppers':
        from sjds.common import load_table, split, column_types
        src = __import__('paths').SCENARIO_TAB; meta = json.loads((src / 'sjds2/meta/shoppers.json').read_text())
        t, e = split(load_table(src / meta['file'], meta), 9864)
    else:
        from v2.setup_data import setup, column_types
        meta, t, e, *_ = setup(name)
    disc = Discretizer(t, column_types(t))
    def pair(a, b):
        x, y = disc(a), disc(b)
        v = np.column_stack([pd.factorize(pd.concat([x[c], y[c]]))[0] for c in x])
        w = np.r_[np.full(len(a), 1 / len(a)), np.full(len(b), -1 / len(b))]
        return np.mean([.5 * np.abs(np.bincount(v[:, i] * (v[:, j].max() + 1) + v[:, j], weights=w)).sum() for i, j in it.combinations(range(v.shape[1]), 2)])
    for m in ['CTGAN', 'TVAE', 'TabDDPM']:
        for s in range(1214, 1219):
            x = pd.read_csv(f'v3/baselines/{name}/{m}_{s}.csv', dtype={c: str for c in meta.get('categorical', [])})[list(t)].astype(t.dtypes)
            A, B = disc(x), disc(e)
            rows.append(dict(dataset=name, method=m, seed=s, pair=pair(x, e), c2st=c2st(A.sample(len(e), random_state=s), B)))
        print(name, m, flush=True)
d = pd.DataFrame(rows); d.to_csv('v3/baselines/scores.csv', index=False)
print(d.groupby(['dataset', 'method'])[['pair', 'c2st']].agg(['mean', 'std']).round(4).to_string())
