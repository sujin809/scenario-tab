"""v3/maps.py for Shoppers (all three types), then v3/plot.py drawing -> v3/shoppers_auto/ (SHOP_AXIS=auto)"""
from v3.shop_gen import *
from sklearn.preprocessing import OneHotEncoder
from umap import UMAP
frames = {'Real': pd.concat([e, h[h[group].isin(groups)]], ignore_index=True)}
frames['Real']['kind'] = np.r_[np.ones(len(e)), np.repeat(3, len(frames['Real']) - len(e))]
frames['Real'].loc[mask(frames['Real'], cards).any(1), 'kind'] = 2
for m in ['v1', 'v2', 'v3']:
    frames[m] = pd.concat([read(m, k, 1214).assign(kind=k) for k in [1, 2, 3]], ignore_index=True)
d = pd.concat([x.assign(method=m) for m, x in frames.items()], ignore_index=True)
q = t[num].quantile(.05); s = t[num].quantile(.95) - q; s = s.where(s > 0, t[num].max() - t[num].min()).clip(lower=1)
enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore', dtype=np.float32).fit(t[cat])
x = np.column_stack([enc.transform(d[cat]) * .5, ((d[num] - q) / s).to_numpy(dtype=np.float32)])
idx = np.random.default_rng(1215).permutation(len(x))
p = UMAP(n_neighbors=30, min_dist=.12, metric='manhattan', random_state=1215, n_jobs=1).fit_transform(x[idx])[np.argsort(idx)]
if np.ptp(p[:, 0]) < np.ptp(p[:, 1]): p = p[:, ::-1]
d['x'], d['y'] = p.T; d[['method', 'kind', 'x', 'y']].to_csv(root / 'points_all.csv', index=False)
print(d.groupby(['method', 'kind']).size())
