"""Independent age-truncation experiment. The 61-75 range is supplied."""
import numpy as np
import pandas as pd
from study_data import out, repo, s, t, truth_impossible_pairs
from replay import N
from scenario_tab import prep
from scenario_tab.metrics import mean_tvd
from scenario_tab.cltree import CLTree
from scenario_tab.schema import Schema
from copy import deepcopy
a = pd.read_csv(repo / 'data/adult/adult-all.csv', header=None, names=prep.RAW_COLS)[prep.COLS]
perm = np.random.default_rng(0).permutation(len(a))
assert a.iloc[perm[:len(t.raw)]].reset_index(drop=True).equals(t.raw)
tr = t.raw.query('age<=60').copy()
te = a.iloc[perm[len(t.raw):]].query('age<=75').copy()
edges = {c: prep.quantile_edges(tr[c], c) for c in s.num}
edges['age'] = [22, 26, 30, 33, 37, 41, 45, 51, 55]
cats = {c: [f'b{k}' for k in range(len(edges[c]) + 1)] if c in s.num else sorted(tr[c].unique()) for c in s.cols}
sc = Schema(s.cols, s.num, cats, edges)


def encode(d):
    return np.stack([sc.bin_codes(c, d[c].values) if c in sc.num else pd.Categorical(d[c], categories=sc.cats[c]).codes for c in s.cols], 1).astype(int)
X = encode(tr)
assert np.min(X) >= 0
T = encode(te)
ok = (T >= 0).all(axis=1)
print('outside categories', sum(~ok))
T = T[ok]
te = te.loc[ok]
te = te.reset_index(drop=True)
ev = deepcopy(sc)
ev.K[0] += 3


def ages(z, raw):
    z = z.copy()
    z[:, 0] = np.searchsorted(edges['age'] + [60, 65, 70], np.asarray(raw))
    return z
T = ages(T, te.age)
tail = T[:, 0] >= 10
print('train<=60', len(tr), 'test', len(T), 'tail', tail.sum())


def invalid(x):
    m = np.zeros(len(x), bool)
    for a, b, c, d in truth_impossible_pairs(sc) | {('marital-status', k, 'relationship', 'Unmarried') for k in ['Married-civ-spouse', 'Married-AF-spouse']}:
        if b in sc.cats[a] and d in sc.cats[c]:
            m |= (x[:, sc.index[a]] == sc.cats[a].index(b)) & (x[:, sc.index[c]] == sc.cats[c].index(d))
    return m
tree = CLTree(sc.K).fit(X)


def gen(n, cond, rng):
    z = tree.sample(2 * n, cond, rng)
    z = z[~invalid(z)][:n]
    assert len(z) == n and (z >= 0).all()
    return prep.to_raw_values(sc, z, tr, rng)
n = round(N * ((t.raw.age > 60) & (t.raw.age <= 75)).sum() / (t.raw.age <= 75).sum())
print('budget', n)
ls = []
for seed in range(1214, 1219):
    bg = gen(N, None, np.random.default_rng(seed))
    m = [None] * sc.d
    m[0] = np.eye(sc.K[0])[-1]
    new = gen(n, m, np.random.default_rng(seed + 99))
    for mode in ['no_tail', 'uniform', 'decay']:
        d = bg.copy()
        if mode != 'no_tail':
            ag = np.arange(61, 76)
            w = np.exp((-0.1 if mode == 'decay' else 0) * (ag - 61))
            block = new.copy()
            block['age'] = np.random.default_rng(seed + 500).choice(ag, n, p=w / w.sum())
            d = pd.concat([bg.iloc[:N - n], block], ignore_index=True).sample(frac=1, random_state=seed)
        z = ages(encode(d), d.age)
        flag = z[:, 0] >= 10
        assert len(z) == N and flag.sum() == (0 if mode == 'no_tail' else n) and (not invalid(z).any())
        if seed == 1214 and mode == 'decay':
            d.to_csv(out / 'Age_61_75.csv', index=False)
        for name, f, g in [('all', np.ones(len(z), bool), np.ones(len(T), bool)), ('tail', flag, tail)] + [(nm, z[:, 0] == j, T[:, 0] == j) for j, nm in enumerate(['61-65', '66-70', '71-75'], 10)]:
            ls.append(dict(
                seed=seed,
                method=mode,
                group=name,
                actual_n=f.sum(),
                test_n=g.sum(),
                pair_tvd=mean_tvd(ev, z[f], T[g], 2) if f.any() else np.nan,
                synthetic_income=z[f, -1].mean() if f.any() else np.nan,
                actual_income=T[g, -1].mean(),
                synthetic_hours=d.loc[f, 'hours-per-week'].mean(),
                actual_hours=te.loc[g, 'hours-per-week'].mean()
            ))
frame = pd.DataFrame(ls)
frame.to_csv(out / 'age_runs.csv', index=False)
v = frame.groupby(['method', 'group']).mean(numeric_only=True).drop(columns='seed')
print(v.to_string())
v.to_csv(out / 'age_summary.csv')
