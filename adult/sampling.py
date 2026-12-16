from pathlib import Path
import json, itertools as it
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

root = Path(__file__).parent
meta = json.load(open(Path("sjds/meta/adult.json")))
raw = pd.read_csv(
    Path("data/adult/adult-all.csv"),
    header=None,
    names=meta["raw_columns"],
    skipinitialspace=True,
).drop(columns=meta["drop"])
ix = np.random.default_rng(0).permutation(len(raw))
train, test = [raw.iloc[i].reset_index(drop=True) for i in (ix[:39073], ix[39073:])]
cols = list(train)
num = ["age", "capital-gain", "capital-loss", "hours-per-week"]
cat = [c for c in cols if c not in num]
cards = [c["conditions"] for c in json.load(open(Path("adult/cards.json")))]
seeds = range(1214, 1219)


def violations(d, rules):
    return np.logical_or.reduce([d.eval(r, engine="python").to_numpy() for r in rules])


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


def pair(a, b, tr):
    d = pd.concat([a, b], ignore_index=True)
    for i in num:
        z = tr[i]
        z = z[z > 0] if i.startswith("capital") else z
        d[i] = np.searchsorted(np.unique(np.quantile(z, np.linspace(0, 1, 9))), d[i])
    x = np.column_stack([pd.factorize(d[i])[0] for i in cols])
    tv = []
    for i, j in it.combinations(range(len(cols)), 2):
        z = x[:, i] * (1 + x[:, j].max()) + x[:, j]
        tv.append(
            abs(
                np.bincount(
                    z,
                    weights=np.r_[
                        np.full(len(a), 1 / len(a)), np.full(len(b), -1 / len(b))
                    ],
                )
            ).sum()
            / 2
        )
    return np.mean(tv)
