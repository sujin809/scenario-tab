"""Post-hoc matched reference ablation for two bounded age bands with relationship Husband."""
import numpy as np
import pandas as pd
from study_data import h, out, s, t
from replay import N, bad, decoded, draw, modelauc, pair, risk
from scenario_tab.cards import in_region
from scenario_tab.cltree import CLTree
records = []
for case in [z for z in h if z['id'] in ('hide_6', 'hide_9')]:
    tag = case['id']
    flag = case['hit']
    obs = t.X[~flag]
    raw = t.raw.loc[~flag]
    m = [v.astype(float) if not v.all() else None for v in case['region']]
    lo = int(s.edges['age'][np.flatnonzero(m[0])[0] - 1]) + 1
    hi = int(s.edges['age'][np.flatnonzero(m[0])[-1]])
    test = t.X_test
    ht = in_region(test, m)
    target = round(N * flag.mean())
    tree = CLTree(s.K).fit(obs)
    ref = (raw.relationship == 'Husband') & raw.age.between(lo - 5, hi + 5)
    local = obs[ref.to_numpy()]
    assert not in_region(local, m).any()
    ix = [j for j in range(s.d) if j not in (0, 5)]
    near = CLTree([s.K[j] for j in ix]).fit(local[:, ix])
    for seed in range(1214, 1219):
        base, _ = draw(tree, None, N, np.random.default_rng(seed))
        for n in [target, 1000] if tag == 'hide_9' else [target]:
            rest = base[~in_region(base, m)]
            if len(rest) < N - n:
                extra, _ = draw(tree, None, N - n - len(rest), np.random.default_rng(seed + 67), excluded=m)
                rest = np.vstack((rest, extra))
            for mode in ('global', 'nearby'):
                rng = np.random.default_rng(seed + 19)
                if mode == 'global':
                    part, _ = draw(tree, m, n, rng, soft=risk(obs, m))
                else:
                    x = np.zeros((2 * n, s.d), int)
                    x[:, 0] = np.flatnonzero(m[0])[0]
                    x[:, 5] = np.flatnonzero(m[5])[0]
                    x[:, ix] = near.sample(len(x), None, rng)
                    part = x[~bad(x)][:n]
                z = np.vstack([part, rest[:N - n]])
                assert len(z) == N and in_region(z, m).sum() == n and (not bad(z).any())
                auc, u = modelauc(z, test, ht)
                records.append(dict(
                    hide=tag,
                    assigned=n,
                    method=mode,
                    seed=seed,
                    ref_n=len(local),
                    pair_tvd=pair(z, test),
                    inner_tvd=pair(part, test[ht]),
                    high_income=part[:, -1].mean(),
                    test_high_income=test[ht, -1].mean(),
                    auc=auc,
                    group_auc=u
                ))
                if mode == 'nearby' and tag == 'hide_9' and (seed == 1214):
                    data = decoded(z[np.random.default_rng(seed + 18).permutation(N)], raw, seed)
                    assert ((data.relationship == 'Husband') & data.age.between(lo, hi)).sum() == n
                    data.to_csv(out / f'Reference_{n}.csv', index=False)
a = pd.DataFrame(records)
a.to_csv(out / 'reference_runs.csv', index=False)
b = a.groupby(['hide', 'assigned', 'method']).mean(numeric_only=True).drop(columns='seed')
b.to_csv(out / 'reference_summary.csv')
print(b.to_string())
