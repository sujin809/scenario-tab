"""Joint 2D shared UMAP: Real (as in v3/maps.py) + SJDS v3 (T1/T2/T3, seed 1214) + CTGAN/TVAE/TabDDPM (seed 1214 bench tables).
Same settings as v3/maps.py. Usage: python -m v3.maps_base adult|default|shoppers"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
name = sys.argv[1]
bench = Path('v3/baselines') / name
if name == 'shoppers':
    os.environ['SHOP_AXIS'] = 'auto'
    from v3.shop_gen import *
    real = pd.concat([e, h[h[group].isin(groups)]], ignore_index=True)
    real['kind'] = np.r_[np.ones(len(e)), np.repeat(3, len(real) - len(e))]
    real.loc[mask(real, cards).any(1), 'kind'] = 2
    v3 = pd.concat([read('v3', k, 1214).assign(kind=k) for k in [1, 2, 3]], ignore_index=True)
    cat_cols = meta['categorical']; T = t
else:
    import v3.run as run
    run.configure()
    from v3.core import *
    real = pd.concat([e, h[h[group].isin(groups)]], ignore_index=True)
    real['kind'] = np.r_[np.ones(len(e)), np.repeat(3, len(real) - len(e))]
    real.loc[mask(real).any(1), 'kind'] = 2
    v3 = pd.concat([read('v3', k, 1214).assign(kind=k) for k in [1, 2, 3]], ignore_index=True)
    cat_cols = [c for c, k in column_types(t).items() if k == 'cat']; T = t
from sklearn.preprocessing import OneHotEncoder
from umap import UMAP
from sjds.common import column_types as ct
frames = {'Real': real, 'v3': v3}
for m in ['CTGAN', 'TVAE', 'TabDDPM']:
    x = pd.read_csv(bench / f'{m}_1214.csv', dtype={c: str for c in meta.get('categorical', [])})
    frames[m] = x[list(T)].astype(T.dtypes).assign(kind=1)
d = pd.concat([x.assign(method=m) for m, x in frames.items()], ignore_index=True)
types_ = ct(T)
if name == 'shoppers': types_[axis] = 'num'
cat = [c for c, k in types_.items() if k == 'cat']; num = [c for c in T if c not in cat]
q = T[num].quantile(.05); s = T[num].quantile(.95) - q; s = s.where(s > 0, T[num].max() - T[num].min()).clip(lower=1)
enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore', dtype=np.float32).fit(T[cat])
x = np.column_stack([enc.transform(d[cat]) * .5, ((d[num] - q) / s).to_numpy(dtype=np.float32)])
idx = np.random.default_rng(1215).permutation(len(x))
p = UMAP(n_neighbors=30, min_dist=.12, metric='manhattan', random_state=1215, n_jobs=1).fit_transform(x[idx])[np.argsort(idx)]
if np.ptp(p[:, 0]) < np.ptp(p[:, 1]): p = p[:, ::-1]
d['x'], d['y'] = p.T
Path('v3/umap_baselines').mkdir(exist_ok=True)
d[['method', 'kind', 'x', 'y']].to_csv(f'v3/umap_baselines/{name}_points.csv', index=False)
print(name, d.groupby(['method', 'kind']).size().to_dict())
