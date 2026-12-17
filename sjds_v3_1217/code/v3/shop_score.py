"""Shoppers analog of v3/score.py (mixing + T3 trend) and v3/hold.py (masked-combination recovery)."""
from v3.shop_gen import *
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.preprocessing import OrdinalEncoder
OUT = root / 'scores'; OUT.mkdir(exist_ok=True)
enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1).fit(disc(t))
ref = enc.transform(disc(e))
r = np.concatenate([np.partition(cdist(q, ref, 'hamming'), 5, axis=1)[:, 5] for q in np.array_split(ref, 16)])
def cover(x):
    z = enc.transform(disc(x))
    return 100 * (np.concatenate([cdist(q, z, 'hamming').min(1) for q in np.array_split(ref, 16)]) <= r).mean()
def stats(x):
    a = x[axis] / (1 if AUTO else 1000); b = x[core]; y = x[target].eq(pos).astype(float)   # SHOPPERS: slopes per 1,000 s of PRD
    return np.array([np.polyfit(a, b, 1)[0], np.polyfit(a, y, 1)[0] * 100, spearmanr(b, y).statistic, b.mean(), y.mean() * 100])
detail = []; new = []
for s in seeds:
    a, b, main = [read('v3', k, s) for k in (1, 2, 3)]
    mix = []
    for x, n in zip([a, b, main], [9800, 100, 100]):
        mix.append(x.sample(n, random_state=s))
    ix = np.random.default_rng(s).permutation(10000)
    y = pd.concat(mix).iloc[ix]
    assert mask(y, cards).sum() == 100 and (y[axis] > cut).sum() == 100
    y.to_csv(root / 'gen' / f'mixed_{s}.csv', index=False)
    ab = pd.concat([a.sample(9900, random_state=s), b.sample(100, random_state=s)])
    new.append(dict(seed=s, pair1=pair(a, e), pair12=pair(ab, e), unique=100 * len(b.drop_duplicates()) / len(b),
                    cov2=cover(b), cov12=cover(ab), cov1=cover(a), pair_mix=pair(y, e)))
    for mode in ['off', 'v3', 'reverse']:
        c = read(mode, 3, s)
        assert c[[group, axis]].equals(main[[group, axis]])
        for g in groups:
            x = c[c[group] == g]; real = h[h[group] == g]
            u, v = stats(x), stats(real)
            detail.append([mode, s, g, len(real), pair(x, real, True), *abs(u - v), *u, *v])
    print(s, flush=True)
df = pd.DataFrame(detail, columns='mode seed group n tv slope rate rho core_error positive_error core_slope rate_slope corr mean positive true_slope true_rate true_corr true_mean true_positive'.split())
df.to_csv(OUT / 'trend.csv', index=False)
agg = df.groupby(['mode', 'seed']).mean(numeric_only=True)
diff = agg.loc['v3'] - agg.loc['off']
pd.DataFrame(new).to_csv(OUT / 'expand.csv', index=False)
for key, frame in [('new', pd.DataFrame(new).set_index('seed')), ('paired', diff), *((m, agg.loc[m]) for m in ['v3', 'off', 'reverse'])]:
    frame.agg(['mean', 'std']).T.to_csv(OUT / f'{key}_summary.csv')
print('eval hits', mask(e, cards).sum(0), 'hidden per group', h[group].value_counts().to_dict())

# ---------------- hold.py ----------------
cs = []; held = np.zeros(len(t), bool)
for card in cards:
    keys = list(card)
    for vals, n in t.value_counts(keys).items():
        if n < 100: break
        c = dict(zip(keys, vals)); hit = (t[keys] == pd.Series(c)).all(axis=1).values
        if (held & hit).any(): continue
        x = t[~(held | hit)]
        if min((x[list(q)] == pd.Series({j: c[j] for j in q})).all(axis=1).sum() for q in it.combinations(keys, 2)) < 20: continue  # SHOPPERS: pair threshold 20 like the Gate
        cs.append(c); held |= hit; break
print(cs, held.sum(), flush=True)
train2 = t[~held].reset_index(drop=True)
acc = llm_cards(train2)
lab2, ss2 = S.partition(train2, acc)
bins = Discretizer(train2, column_types(train2))
def loss(a, b, c):
    x, y = [bins(u).drop(columns=list(c)) for u in [a, b]]
    def tv(p, q): return p.value_counts(normalize=True).subtract(q.value_counts(normalize=True), fill_value=0).abs().sum() / 2
    return np.mean([tv(x[i], y[i]) for i in x]), np.mean([tv(x[list(q)], y[list(q)]) for q in it.combinations(x, 2)])
rows = []
for mode in ['v1', 'v3', 'noLLM']:
    ms, _ = two(train2, cs, lab2, mode)
    for s in seeds:
        fake = two_draw(ms, cs, s, P.allocate(np.ones(len(cs)), 10000))
        for j, c in enumerate(cs):
            a, b = [x[(x[list(c)] == pd.Series(c)).all(axis=1)] for x in [fake, t]]
            assert not (train2[list(c)] == pd.Series(c)).all(axis=1).any()
            u, v = loss(a, b, c)
            rows.append(dict(method=mode, seed=s, card=j, conditions=json.dumps(c, default=str), n=len(b), marginal=u, pair=v))
    print(mode, flush=True)
hd = pd.DataFrame(rows); hd.to_csv(OUT / 'hold.csv', index=False)
hd.groupby(['method', 'seed'])[['marginal', 'pair']].mean().groupby(level=0).agg(['mean', 'std']).to_csv(OUT / 'hold_summary.csv')
