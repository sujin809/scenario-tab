"""Shoppers T1/T2/T3 generation on the restricted (PRD <= p90) training table.
Mirrors v3/t1.py + shoppers.generate (T1), v3/run.py + v3/extend.py (T2 two/fit/collect, T3 build/decoder)."""
from v3.shop_core import *
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression
from scipy.special import softmax
num = [c for c, k in types.items() if k == 'num']
cat = [c for c in cols if c not in num]
cards = load_cards()
three = json.loads((T3 / 'T3_accepted.json').read_text())
group = next(iter(three[0]['conditions']))
groups = [c['conditions'][group] for c in three]
core = three[0]['core']
fixed = [axis, group, target, core]
GEN = root / 'gen'; GEN.mkdir(exist_ok=True)

# ---------------- extend.py copies ----------------
def contextual(x, local, l, semantic):
    z = build_card(x, meta)[1](x); Mx = matrix(z); v = z.loc[local]
    if not semantic: return blend(Mx, v)
    local_lab = l[np.asarray(local)]
    return sum((local_lab == u).mean() * blend(Mx, v[local_lab == u]) for u in np.unique(local_lab))
def fit(tr, fx, size, seq):
    order_ = seq
    levels = {i: sorted(tr[i].unique()) for i in cols if i not in num}
    def enc(df, i):
        if i in num: return df[[i]].to_numpy()
        ix = pd.Categorical(df[i], categories=levels[i]).codes
        assert min(ix) >= 0
        return np.eye(len(levels[i]))[ix]
    x = np.column_stack([enc(tr, i) for i in fx])
    models = {}
    for i in order_[len(fx):]:
        m = (DecisionTreeRegressor if i in num and tr[i].nunique() > 15 else DecisionTreeClassifier)(min_samples_leaf=size, random_state=1215).fit(x, tr[i])
        leaf = m.apply(x); idx = leaf.argsort(kind='stable'); ns = np.bincount(leaf)
        models[i] = m, idx, ns, ns.cumsum() - ns
        x = np.column_stack([x, enc(tr, i)])
    def draw(d, rng):
        x = np.column_stack([enc(d, i) for i in fx])
        for i, (m, idx, ns, offset) in models.items():
            a = m.apply(x)
            d[i] = tr[i].to_numpy()[idx[offset[a] + rng.integers(ns[a])]]
            x = np.column_stack([x, enc(d, i)])
        return d[cols]
    return draw
def collect(n, make, ok):
    parts = []; raw = bad = total = 0
    for j in range(40):
        d = make(int((n - total) * 1.15) + 10)
        keep = ok(d) & ~violations(d, rules)
        parts.append(d[keep]); raw += len(d); bad += int((~keep).sum()); total += int(keep.sum())
        if total >= n: break
    assert total >= n
    return pd.concat(parts, ignore_index=True).iloc[:n].copy(), raw, bad
def two(train, cs, l, mode):
    ms = []; seqs = []
    for c in cs:
        near = (train[list(c)] == pd.Series(c)).sum(axis=1) >= 2
        mat = None if mode == 'v1' else contextual(train, near, l, mode == 'v3')
        seq = order(c, mat); seqs.append(seq); ms.append(fit(train, c, 100, seq))
    return ms, seqs
def two_draw(ms, cs, s, ns):
    rng = np.random.default_rng(s); parts = []
    for c, m, n in zip(cs, ms, ns):
        def ok(x): return np.column_stack([(x[list(q)] == pd.Series(q)).all(axis=1) for q in cs]).sum(1) == 1
        d, _, _ = collect(n, lambda k: m(pd.DataFrame(c, index=range(k)).astype({j: t[j].dtype for j in c}), rng), ok)
        parts.append(d)
    return pd.concat(parts).sample(frac=1, random_state=s)

# T3 core bins. SHOPPERS: PageValues quartiles are all 0 (78% zeros) -> bins = {0} + terciles of positive values.
pv = t[core][t[core] > 0]
EDGES = np.unique(t[core].quantile([0.25, 0.5, 0.75]).values) if AUTO else np.unique(np.r_[np.nextafter(0, 1), pv.quantile([1/3, 2/3]).values])
def build(g, shift):
    """extend.build with age -> PRD. Window (p80,p90] in 10 bins of width wbin (Adult: 10 years);
    extrapolation (p90,p97] in 8 steps of width `step` (Adult: 8 years). Bin j is chosen as in the original, then
    PRD is drawn uniformly inside that step (SHOPPERS: continuous axis)."""
    k = cut
    z = t[t[axis].gt(lo80) & t[axis].le(cut) & t[group].eq(g) & ~violations(t, rules)].reset_index(drop=True)
    wb = np.clip(np.ceil((z[axis] - lo80) / wbin).astype(int), 1, 10)
    counts = np.bincount(wb, minlength=11)[1:]
    slope = np.clip(np.polyfit(np.arange(10), np.log(counts + 0.5), 1)[0], -0.25, 0.25)   # per window bin
    js = np.arange(1, 9)
    centers = k + step * js if AUTO else k + step * (js - .5)   # integer axis: the 8 ages themselves
    p = softmax(slope * (centers - k) / wbin)
    y = np.digitize(z[core], EDGES) * 2 + z[target].eq(pos).astype(int)
    m = LogisticRegression(C=0.25, max_iter=500).fit((z[axis].values[:, None] - k) / (5 * wbin), y)
    b = z[axis].values >= k - 4 * wbin
    def generate(kind, seed, n=10000):
        rng = np.random.default_rng(seed)
        j = rng.choice(js, n, p=p)
        uniforms = np.random.default_rng(seed + 10000).random(n)
        inside = 1 - np.random.default_rng(seed + 20000).random(n)        # (0,1]
        ix = np.zeros(n, int)
        for a, ctr in zip(js, centers):
            sel = np.flatnonzero(j == a)
            pr = m.predict_proba([[(ctr - k) / (5 * wbin)]])[0]
            score = m.classes_ % 2 if shift['variable'] == target else (m.classes_ // 2) / len(EDGES)
            tilted = softmax(np.log(pr) + kind * shift['direction'] * a / 8 * score) if kind else pr
            if seed == 1214:
                with (T3 / f'prob_{g}_{kind}.jsonl').open('w' if a == 1 else 'a') as f:
                    print(json.dumps(dict(step=int(a), prd=float(ctr), classes=m.classes_.tolist(), base=pr.tolist(), after=tilted.tolist(),
                                          before_mean=float(pr @ score), after_mean=float(tilted @ score))), file=f)
            bands = m.classes_[np.minimum(np.searchsorted(tilted.cumsum(), uniforms[sel]), len(m.classes_) - 1)]
            for c in m.classes_:
                pool = np.flatnonzero((y == c) & b)
                if len(pool) < 8: pool = np.flatnonzero(y == c)
                loc = sel[bands == c]
                ix[loc] = rng.choice(pool, len(loc))
        d = z.iloc[ix].reset_index(drop=True).copy()
        d[axis] = (k + step * j).astype(t[axis].dtype) if AUTO else k + step * (j - 1 + inside)
        return d
    return generate, dict(group=g, slope_per_window_bin=float(slope), p=p.tolist(), classes=m.classes_.tolist(), window_rows=len(z))
def decoder(tr, size, order_):
    levels = {c: sorted(tr[c].unique()) for c in cat}
    def encode(d, c):
        if c in num: return d[[c]].to_numpy()
        idx = pd.Categorical(d[c], categories=levels[c]).codes
        assert min(idx) >= 0
        return np.eye(len(levels[c]))[idx]
    X = np.column_stack([encode(tr, i) for i in fixed])
    models = []
    for c in order_[4:]:
        tree = (DecisionTreeRegressor if c in num else DecisionTreeClassifier)(min_samples_leaf=size, random_state=1215).fit(X, tr[c])
        leaf = tree.apply(X); ix = leaf.argsort(kind='stable'); ns = np.bincount(leaf)
        models.append((c, tree, ix, ns, ns.cumsum() - ns)); X = np.column_stack([X, encode(tr, c)])
    def draw(d, rng):
        d = d[fixed].copy()
        X = np.column_stack([encode(d, i) for i in fixed])
        for c, m, ix, ns, offset in models:
            a = m.apply(X)
            d[c] = tr[c].to_numpy()[ix[offset[a] + rng.integers(ns[a])]]
            X = np.column_stack([X, encode(d, c)])
        return d[cols]
    return draw, order_

def trace(x, k, s, ids, mode):
    x = x.reset_index(drop=True)
    save(x, mode, k, s, cards)
    pd.DataFrame(dict(row_id=np.arange(1, len(x) + 1), uid=ids, seed=s, kind=k, mode=mode)).to_csv(GEN / f'{mode}_T{k}_{s}.trace.csv', index=False)

if __name__ == '__main__':
    log = {}
    # ---- T1 on the restricted table (shoppers.generate with train swapped) ----
    sh.train, sh.types = t, types
    sh.bins = build_card(t, meta)[1](t)
    sh.out = GEN / 't1raw'; sh.out.mkdir(exist_ok=True)
    mi = sh.matrix(sh.bins)
    for method, sd in [('v3', list(seeds)), ('v1', [1214]), ('v2', [1214])]:
        sh.seeds = sd
        if not all((sh.out / f'{method}_{s}.csv').exists() for s in sd):
            sh.generate(method, sh.statistical_groups(mi) if method == 'v2' else ss, mi)
        groups_ = json.loads((sh.out / f'{method}_cards.json').read_text())['groups']
        for s in sd:
            a = sh.read(method, s).astype(t.dtypes)
            ids = labels(a, groups_)
            bad = mask(a, cards).any(1)
            log[f'T1_{method}_{s}_removed'] = int(bad.sum())
            for i in np.flatnonzero(bad):
                pool = np.flatnonzero((ids == ids[i]) & ~bad)
                a.iloc[i] = a.iloc[np.random.default_rng(s + i).choice(pool)]
            trace(a, 1, s, ids, method)
        print('T1', method, flush=True)
    # ---- T2: v3 = LLM-stratified local order; v1 = fixed column order; v2 = statistical local (noLLM) ----
    for method, mode, sd in [('v3', 'v3', list(seeds)), ('v1', 'v1', [1214]), ('v2', 'noLLM', [1214])]:
        ms, seqs = two(t, cards, lab, mode)
        log[f'T2_{method}_orders'] = seqs
        for s in sd:
            rng = np.random.default_rng(s); parts = []
            for c, m, n in zip(cards, ms, P.allocate(np.ones(len(cards)), 10000)):
                x, raw, bad = collect(n, lambda size: m(pd.DataFrame(c, index=range(size)).astype({j: t[j].dtype for j in c}), rng), lambda x: mask(x, cards).sum(1) == 1)
                log.setdefault(f'T2_{method}_{s}', []).append([raw, bad]); parts.append(x)
            x = pd.concat(parts).sample(frac=1, random_state=s)
            assert all(x[j].isin(t[j]).all() for j in cols if types[j] == 'cat')
            trace(x, 2, s, np.array([f'T2_{i}' for i in range(len(cards))])[mask(x, cards).argmax(1)], method)
        print('T2', method, flush=True)
    # ---- T3 ----
    src = t[t[axis].gt(lo80) & t[group].isin(groups) & ~violations(t, rules)]
    parts = {}
    arms = [('off', 0, 'v3'), ('v3', .25, 'v3'), ('reverse', -.25, 'v3'), ('v1', 0, 'v1'), ('v2', 0, 'v2')]
    for j, (g, card) in enumerate(zip(groups, three)):
        seqs = {'v3': order(fixed, contextual(src, src[group] == g, lab[src.index], True)),
                'v2': order(fixed, contextual(src, src[group] == g, lab[src.index], False)),
                'v1': order(fixed, None)}
        log[f'T3_{g}_orders'] = seqs
        decs = {k: decoder(src, 50, q)[0] for k, q in seqs.items()}
        generate, info = build(g, card['shifts'][0]); log[f'T3_{g}_build'] = info
        for s in seeds:
            for mode, strength, dk in arms:
                if mode in ('v1', 'v2') and s != 1214: continue
                proto = generate(strength, s + j * 100, 5000)
                rng = np.random.default_rng(s + j * 100 + 500)
                idx = proto.index; res = []; removed = 0
                for _ in range(40):
                    y = decs[dk](proto.loc[idx], rng)
                    bad = violations(y, rules) | mask(y, cards).any(1)
                    removed += int(bad.sum()); res.append(y[~bad]); idx = y.index[bad]
                    if not len(idx): break
                x = pd.concat(res).sort_index()
                assert len(x) == 5000 and x[fixed].equals(proto[fixed])
                log[f'T3_{s}_{mode}_{g}_removed'] = removed
                parts.setdefault((s, mode), []).append(x)
        print('T3', g, flush=True)
    for (s, mode), xs in parts.items():
        trace(pd.concat(xs), 3, s, np.repeat([c['uid'] for c in three], 5000), mode)
    dump(root / 'gen' / 'orders.json', log)
    print('done')
