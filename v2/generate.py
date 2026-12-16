from v2.setup_data import *
from sjds import sampler as P, scenario as S
from sjds.profile import nmi, build_card
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression
from scipy.special import softmax
import sys, itertools as it

name = sys.argv[1]
meta, tr, _, _, axis, high, out = setup(name)
target = meta["target"]
cols = list(tr)
types = column_types(tr)
cat = [c for c in cols if types[c] == "cat"]
num = [c for c in cols if c not in cat]
z = Discretizer(tr, types)(tr)
mi = {c: {d: nmi(z[c], z[d]) for d in cols if d != c} for c in cols}
# Assign observed cells from the most dependent non-target categorical pair.
cats = [i for i in cat if i != target]
pair = max(it.combinations(cats, 2), key=lambda p: mi[p[0]][p[1]])
ss = []
for values, n in tr.value_counts(subset=list(pair)).head(12).items():
    if n >= 100:
        ss.append(
            dict(
                uid=f"s{len(ss) + 1}",
                conditions={k: {"in": [v]} for k, v in zip(pair, values)},
            )
        )
# Join three frequent pairs, not the full Cartesian product of raw rows.
levels = {
    c: [
        v
        for v, n in tr[c].value_counts().items()
        if n >= 100 and str(v) not in ("?", "unknown")
    ]
    for c in cols
    if c not in [target, axis]
}
eligible = [c for c, l in levels.items() if len(l) >= 2]
pairs = {
    (a, b): tr.groupby([a, b]).size().loc[lambda x: x >= 50].to_dict()
    for a, b in it.combinations(eligible, 2)
}
candidates = []
for a, b, c in it.combinations(eligible, 3):
    if sum(i in num for i in [a, b, c]) > 1:
        continue
    if max(mi[i][j] for i, j in it.combinations([a, b, c], 2)) > 0.35:
        continue
    p, q, r = pairs[a, b], pairs[a, c], pairs[b, c]
    potential = []
    for (i, j), n in p.items():
        if i not in levels[a] or j not in levels[b]:
            continue
        for k in levels[c]:
            support = min(n, q.get((i, k), 0), r.get((j, k), 0))
            if support:
                potential.append((support, (i, j, k)))
    if potential:
        seen = set(tr[[a, b, c]].itertuples(index=False, name=None))
        for v, t in potential:
            if t not in seen:
                candidates.append((v, dict(zip([a, b, c], t))))
cards = []
support = []
for v, d in sorted(candidates, key=lambda p: -p[0]):
    if any(
        set(d) == set(old) or len(set(d.items()) & set(old.items())) >= 2
        for old in cards
    ):
        continue
    cards.append(d)
    support.append(int(v))
    if len(cards) == 3:
        break
print(pair, len(candidates), cards, support, flush=True)
assert len(cards) == 3


def type2_masks(x):
    return np.column_stack([mask(x, c) for c in cards])


def allowed(x, u):
    return (assign(x) == u) & ~type2_masks(x).any(1)


def mask(d, c):
    return np.logical_and.reduce(
        [
            (d[k].between(*v) if isinstance(v, tuple) else d[k].eq(v)).values
            for k, v in c.items()
        ]
    )


def fit(tr, fixed, size):
    order = list(fixed)
    order.extend(c for c in cols if c not in fixed)
    levels = {i: sorted(tr[i].unique()) for i in cols if i not in num}

    def enc(df, i):
        if i in num:
            return df[[i]].to_numpy()
        ix = pd.Categorical(df[i], categories=levels[i]).codes
        assert min(ix) >= 0
        return np.eye(len(levels[i]))[ix]

    x = np.column_stack([enc(tr, i) for i in fixed])
    models = {}
    for i in order[len(fixed) :]:
        m = (
            DecisionTreeRegressor
            if i in num and tr[i].nunique() > 15
            else DecisionTreeClassifier
        )(min_samples_leaf=size, random_state=1215).fit(x, tr[i])
        leaf = m.apply(x)
        idx = leaf.argsort(kind="stable")
        ns = np.bincount(leaf)
        models[i] = m, idx, ns, ns.cumsum() - ns
        x = np.column_stack([x, enc(tr, i)])

    def draw(d, rng):
        x = np.column_stack([enc(d, i) for i in fixed])
        for i, (m, idx, ns, offset) in models.items():
            a = m.apply(x)
            d[i] = tr[i].to_numpy()[idx[offset[a] + rng.integers(ns[a])]]
            x = np.column_stack([x, enc(d, i)])
        return d[cols]

    return draw


def collect(n, make, ok):
    parts = []
    raw = bad = total = 0
    for j in range(40):
        d = make(int((n - total) * 1.15) + 10)
        keep = ok(d) & ~violations(d, meta["rules"])
        parts.append(d[keep])
        raw += len(d)
        bad += int((~keep).sum())
        total += int(keep.sum())
        if total >= n:
            break
    assert total >= n
    return pd.concat(parts, ignore_index=True).iloc[:n].copy(), raw, bad


def assign(x):
    l = np.full(len(x), "s0", object)
    for s in ss:
        l[(l == "s0") & S.match(x, s["conditions"])] = s["uid"]
    return l


assert not type2_masks(tr).any()
lab = assign(tr)
conds = {s["uid"]: list(s["conditions"]) for s in ss}
conds["s0"] = []
counts = P.allocate([(lab == u).mean() for u in conds], 10000)
_, disc = build_card(tr, meta)
z = disc(tr)
cols = list(tr)
mi = {c: {d: nmi(z[c], z[d]) for d in cols if d != c} for c in cols}


def ordering(fixed, dep):
    g = fixed.copy()
    rem = [c for c in cols if c not in g]
    if not dep:
        return g + rem
    while rem:
        c = max(
            rem, key=lambda c: sum(mi[c][d] for d in g) if g else sum(mi[c].values())
        )
        g.append(c)
        rem.remove(c)
    return g


def fixed_sample(m, u, n, rng, k):
    ix = rng.choice(np.flatnonzero(lab == u), n)
    x = m.X[ix].copy()
    for j, (tree, order, freq, starts) in enumerate(m.trees[k:], k + 1):
        leaf = tree.apply(x[:, :j])
        pick = order[starts[leaf] + rng.integers(freq[leaf])]
        x[:, j] = m.X[pick, j]
    return pd.DataFrame(
        {
            c: x[:, j]
            if c in m.numeric
            else np.asarray(m.codes[c])[x[:, j].astype(int)]
            for j, c in enumerate(m.cols)
            if j
        }
    )[cols].astype(tr.dtypes)


cut = tr[axis].max()
step = (high - cut) / 8
boundary = tr[tr[axis] > cut - 12 * step]
options = [
    c
    for c in cats
    if boundary[c].value_counts().iloc[:2].min() >= 100 and boundary[c].nunique() >= 2
]
group = max(options, key=lambda c: mi[axis][c])
groups = list(boundary[group].value_counts().index[:2])
core = max(
    [c for c in num if c != axis and tr[c].value_counts(normalize=True).max() < 0.8],
    key=lambda c: mi[axis][c],
)
fixed = [axis, group, target, core]
rest = [c for c in cols if c not in fixed]


def build(t, k, g, w):
    z = t[
        t[axis].between(k - (w - 1) * step, k)
        & t[group].eq(g)
        & ~violations(t, meta["rules"])
    ].reset_index(drop=True)
    counts = (
        z[axis]
        .value_counts()
        .reindex(k + step * np.arange(1 - w, 1), fill_value=0)
        .values
    )
    slope = np.clip(np.polyfit(np.arange(w), np.log(counts + 0.5), 1)[0], -0.25, 0.25)
    ages = (k + step * np.arange(1, 9)).astype(int)
    p = softmax(slope * (ages - k) / step)
    edges = np.unique(t[core].quantile([0.25, 0.5, 0.75]).values)
    y = np.digitize(z[core], edges) * 2 + z[target].eq(
        sorted(t[target].unique())[-1]
    ).astype(int)
    m = LogisticRegression(C=0.25, max_iter=500).fit(
        (z[axis].values[:, None] - k) / (5 * step), y
    )
    b = z[axis].values >= k - 4 * step

    def generate(kind, seed, n=10000):
        rng = np.random.default_rng(seed)
        age = rng.choice(ages, n, p=p)
        if kind == "boundary":
            ix = rng.choice(np.flatnonzero(b), n)
        else:
            ix = np.zeros(n, int)
            for a in ages:
                sel = np.flatnonzero(age == a)
                pr = m.predict_proba([[(a - k) / (5 * step)]])[0]
                bands = rng.choice(m.classes_, len(sel), p=pr)
                for c in m.classes_:
                    pool = np.flatnonzero((y == c) & b)
                    if len(pool) < 8:
                        pool = np.flatnonzero(y == c)
                    loc = sel[bands == c]
                    ix[loc] = rng.choice(pool, len(loc))
        d = z.iloc[ix].reset_index(drop=True).copy()
        d[axis] = age
        return d

    return generate


def fitcart(tr, size, dep=False):
    order = fixed.copy()
    if dep:
        z = build_card(tr, meta)[1](tr)
        mi = {(a, b): nmi(z[a], z[b]) for a, b in it.combinations(cols, 2)}
        while len(order) < len(cols):
            order.append(
                max(
                    [c for c in cols if c not in order],
                    key=lambda c: sum(mi.get((c, d), mi.get((d, c))) for d in order),
                )
            )
    else:
        order += rest
    levels = {c: sorted(tr[c].unique()) for c in cat}

    def encode(d, c):
        if c in num:
            return d[[c]].to_numpy()
        idx = pd.Categorical(d[c], categories=levels[c]).codes
        assert min(idx) >= 0
        return np.eye(len(levels[c]))[idx]

    X = np.column_stack([encode(tr, i) for i in fixed])
    models = []
    for c in order[4:]:
        tree = (DecisionTreeRegressor if c in num else DecisionTreeClassifier)(
            min_samples_leaf=size, random_state=1215
        ).fit(X, tr[c])
        leaf = tree.apply(X)
        ix = leaf.argsort(kind="stable")
        ns = np.bincount(leaf)
        models.append((c, tree, ix, ns, ns.cumsum() - ns))
        X = np.column_stack([X, encode(tr, c)])

    def draw(d, rng):
        d = d[fixed].copy()
        X = np.column_stack([encode(d, i) for i in fixed])
        for c, m, ix, ns, offset in models:
            a = m.apply(X)
            d[c] = tr[c].to_numpy()[ix[offset[a] + rng.integers(ns[a])]]
            X = np.column_stack([X, encode(d, c)])
        return d[cols]

    return draw, order


def sample(proto, models, m, seed):
    if m == "Base":
        return proto, 0
    rng = np.random.default_rng(seed)
    idx = np.arange(len(proto))
    out = []
    bad = 0
    for _ in range(40):
        d = proto.loc[idx]
        if m == "F5":
            k = rng.choice(["F1", "F2", "F3"], len(d), p=[0.3, 0.4, 0.3])
            x = pd.concat([models[i](d[k == i], rng) for i in np.unique(k)])
        else:
            x = models[m](d, rng)
        reject = violations(x, meta["rules"]) | type2_masks(x).any(1)
        bad += reject.sum()
        out.append(x[~reject])
        idx = x.index[reject]
        if not len(idx):
            break
    y = pd.concat(out).sort_index()
    assert y[fixed].equals(proto[fixed])
    return y, bad


def validate(w):
    losses = []
    for k in [cut - 12 * step, cut - 8 * step]:
        t = tr[tr[axis] <= k]
        bins = Discretizer(t, types)
        for i, g in enumerate(groups):
            real = tr[(tr[axis] > k) & (tr[axis] <= k + 8 * step) & tr[group].eq(g)]
            fake = build(t, k, g, w)("trend", 80 + i, 2000)

            def freq(d):
                return pd.DataFrame(
                    {"x": d[axis], "c": bins.col(d[core]), "y": d[target]}
                ).value_counts(normalize=True)

            losses.append(freq(fake).subtract(freq(real), fill_value=0).abs().sum() / 2)
    return np.mean(losses)


scores = {w: validate(w) for w in [10, 15, 20]}
w = min(scores, key=scores.get)
print(fixed, groups, scores, flush=True)
json.dump(
    dict(
        axis=axis,
        cut=int(cut),
        high=high,
        group=group,
        groups=groups,
        core=core,
        target=target,
        windows=scores,
        window=w,
        type1=ss,
        type2=cards,
        pair_support=support,
    ),
    open(out / "design.json", "w"),
    indent=2,
    default=lambda x: x.item(),
)
if __name__ == "__main__":
    builders = [build(tr, cut, g, w) for g in groups]
    f4 = fitcart(
        tr[
            (tr[axis] > cut - w * step)
            & tr[group].isin(groups)
            & ~violations(tr, meta["rules"])
        ],
        50,
        True,
    )[0]
    for seed in range(1214, 1219):
        proto = pd.concat(
            [b("trend", seed + 100 * i, 5000) for i, b in enumerate(builders)],
            ignore_index=True,
        )
        y, _ = sample(proto, {"F4": f4}, "F4", seed + 500)
        for k, x in [("T3", y), ("Base", proto)]:
            x.to_csv(out / f"tables/{k}_{seed}.csv", index=False)
    print("F4 done", flush=True)
    models = {}
    for c in cards:
        assert (
            not mask(tr, c).any()
            and min(mask(tr, dict(p)).sum() for p in it.combinations(c.items(), 2))
            >= 50
        )
    bmodels = [fit(tr, c, 100) for c in cards]
    for seed in range(1214, 1219):
        rng = np.random.default_rng(seed)
        parts = []
        for (u, cond), n in zip(conds.items(), counts):
            order = ordering(cond, True)
            if tuple(order) not in models:
                print(u, flush=True)
                models[tuple(order)] = P.CARTSynth().fit(tr[order], lab)
            m = models[tuple(order)]

            def draw(k):
                return (
                    fixed_sample(m, u, k, rng, len(cond))
                    if cond
                    else m.sample(u, k, rng)[cols]
                )

            x, _ = P.with_rules(
                draw, n, meta["rules"], rng, keep=lambda x: allowed(x, u)
            )
            parts.append(x)
        a = pd.concat(parts).sample(frac=1, random_state=seed)
        a.to_csv(out / f"tables/T1_{seed}.csv", index=False)
        parts = []
        for c, m, n in zip(cards, bmodels, [3334, 3333, 3333]):
            x, _, _ = collect(
                n,
                lambda k: m(pd.DataFrame(c, index=range(k)), rng),
                lambda x: mask(x, c) & (type2_masks(x).sum(1) == 1),
            )
            parts.append(x)
        pd.concat(parts).sample(frac=1, random_state=seed).to_csv(
            out / f"tables/T2_{seed}.csv", index=False
        )
        print(seed, flush=True)
