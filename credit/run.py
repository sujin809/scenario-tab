import numpy as np, pandas as pd, json
from sjds import sampler as P, scenario as S
from sjds.common import load, column_types
from sjds.profile import build_card

SEEDS = range(1214, 1219)
from pathlib import Path
import itertools as it
from sjds.profile import nmi
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

out = Path("credit")
meta, train, test = load("default")
tr = train[train.AGE <= 50].reset_index(drop=True)
cat = meta["categorical"]
cols = list(tr)
num = [c for c in cols if c not in cat]
resp = json.load(open("credit/responses.json"))
acc, log = S.gate1(resp, tr, column_types(tr), meta, want_type=1, m_min=100)
lab, ss = S.partition(tr, acc, m_min=100)
print(len(tr), len(ss), tr.AGE.min(), tr.SEX.unique(), flush=True)
from sjds.common import violations
from sklearn.linear_model import LogisticRegression
from scipy.special import softmax

rev = "revolving credit (minimum paid)"
cards = [
    dict(LIMIT_BAL=100000, PAY_3="paid in full", PAY_6="2 month(s) delay"),
    dict(LIMIT_BAL=230000, PAY_2="no consumption", PAY_4=rev),
    dict(LIMIT_BAL=280000, PAY_3=rev, PAY_4="no consumption"),
]


def type2_masks(x):
    return np.column_stack([mask(x, c) for c in cards])


def allowed(x, u):
    return (assign(x) == u) & ~type2_masks(x).any(1)


json.dump([ss, cards], open(out / "cards.json", "w"), indent=2, default=str)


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


def build(t, k, g):
    z = t[
        t.AGE.between(k - 14, k)
        & t.SEX.eq(g)
        & ~type2_masks(t).any(1)
        & ~violations(t, meta["rules"])
    ].reset_index(drop=True)
    counts = z.AGE.value_counts().reindex(range(k - 14, k + 1), fill_value=0).values
    slope = np.clip(np.polyfit(np.arange(15), np.log(counts + 0.5), 1)[0], -0.25, 0.25)
    ages = np.arange(k + 1, k + 9)
    p = softmax(slope * (ages - k))
    y = np.digitize(z.LIMIT_BAL, edges) * 2 + z.default.eq("yes").astype(int)
    m = LogisticRegression(C=0.25, max_iter=500).fit((z.AGE.values[:, None] - k) / 5, y)
    b = z.AGE.values >= k - 4

    def generate(kind, seed, n=10000):
        rng = np.random.default_rng(seed)
        age = rng.choice(ages, n, p=p)
        if kind == "boundary":
            ix = rng.choice(np.flatnonzero(b), n)
        else:
            ix = np.zeros(n, int)
            for a in ages:
                sel = np.flatnonzero(age == a)
                pr = m.predict_proba([[(a - k) / 5]])[0]
                bands = rng.choice(m.classes_, len(sel), p=pr)
                for c in m.classes_:
                    pool = np.flatnonzero((y == c) & b)
                    if len(pool) < 8:
                        pool = np.flatnonzero(y == c)
                    loc = sel[bands == c]
                    ix[loc] = rng.choice(pool, len(loc))
        d = z.iloc[ix].reset_index(drop=True).copy()
        d["AGE"] = age
        return d

    return generate


edges = tr.LIMIT_BAL.quantile([0.25, 0.5, 0.75]).values
fixed = ["AGE", "SEX", "default", "LIMIT_BAL"]
rest = [c for c in cols if c not in fixed]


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


if __name__ == "__main__":
    (out / "tables").mkdir(exist_ok=True)
    groups = ["female", "male"]
    builders = [build(tr, 50, g) for g in groups]
    f4 = fitcart(tr[tr.AGE >= 36], 50, True)[0]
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
