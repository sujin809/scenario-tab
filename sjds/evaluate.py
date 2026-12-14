"""Pairwise fidelity, held-out utility, C2ST and paired bootstrap."""

import json
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder

from .core import (
    L,
    T,
    feat,
    freq,
    grp,
    methods,
    sha,
    split,
)
from .sampling import AGE, COLS, SEEDS, T1, H, valid

obs = split()
te = split(True)


def parts(d):
    return dict(
        overall=np.ones(len(d), bool),
        observed=((d.age <= 60) & ~T1(d)).values,
        type1=T1(d).values,
        type2=(d.age > 60).values,
    )


def prep(d):
    e = d.copy()
    e.age = (d.age - 1) // 5
    e[H] = grp(d)
    for col in ["capital-gain", "capital-loss"]:
        v = obs.loc[obs[col] > 0, col]
        edges = np.unique(np.r_[0, np.quantile(v, [0.25, 0.5, 0.75, 1])])
        e[col] = np.searchsorted(edges, d[col].values)
    return e.astype(str)


# Independent scoring vocabulary for histogram alignment. Classifier preprocessing fitted without test data.
def codes(d):
    e = prep(d)
    return np.column_stack([e[k].map(vocab[k]).values for k in COLS]).astype(int)


vocab = {
    k: {x: i for i, x in enumerate(sorted(set(prep(obs)[k]) | set(prep(te)[k])))}
    for k in COLS
}
for x in map(str, range(3, 15)):
    vocab[AGE].setdefault(x, len(vocab[AGE]))
K = [len(vocab[k]) for k in COLS]
pairs = list(combinations(range(13), 2))


def hist(x, i, j):
    return np.bincount(x[:, i] * K[j] + x[:, j], minlength=K[i] * K[j]) / len(x)


def distances(u, v):
    return {
        COLS[i] + "~" + COLS[j]: np.abs(hist(u, i, j) - hist(v, i, j)).sum() / 2
        for i, j in pairs
    }


def target(d):
    return d.income.eq(">50K").to_numpy(int)


def model(d):
    x = prep(d).drop(columns="income")
    enc = OneHotEncoder(handle_unknown="ignore")
    m = LogisticRegression(max_iter=600, solver="liblinear", random_state=0).fit(
        enc.fit_transform(x), target(d)
    )
    return m.predict_proba(enc.transform(prep(te).drop(columns="income")))[:, 1]


def c2st(x, y):
    enc = OneHotEncoder(handle_unknown="ignore")
    # Histogram features and interactions via randomized trees. Shared seed and matched folds.
    m = ExtraTreesClassifier(
        n_estimators=32,
        min_samples_leaf=10,
        n_jobs=2,
        random_state=1214,
        class_weight="balanced",
    )
    X = enc.fit_transform(np.vstack([x, y]))
    z = np.r_[np.zeros(len(x)), np.ones(len(y))]
    pred = cross_val_predict(
        m,
        X,
        z,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=1214),
        method="predict_proba",
    )[:, 1]
    return roc_auc_score(z, pred)


def rare(d):
    return Counter(zip(d.education, d.occupation, d.workclass))


rset = {k for k, v in rare(obs[valid(obs)]).items() if 1 <= v <= 5}


def byocc(d):
    return d.income.eq(">50K").groupby(d.occupation).mean()


def byband(d, k):
    v = d[d.age.between(k, k + 4)]
    return v, freq(v)


def details(y, method, seed):
    out = []
    for k in [61, 66, 71]:
        v, p = byband(y, k)
        for j, label in enumerate(["short", "middle", "long"]):
            h = v.loc[grp(v) == j, H]
            out.append(
                dict(
                    method=method,
                    seed=seed,
                    low=k,
                    g=label,
                    n=len(h),
                    band_n=len(v),
                    share=p[j],
                    band_mean=v[H].mean(),
                    mean=h.mean(),
                    sd=h.std(),
                    q25=h.quantile(0.25),
                    q50=h.median(),
                    q75=h.quantile(0.75),
                )
            )
    return out


def trend(d):
    errors = []
    mix = []
    for k in [61, 66, 71]:
        x, p = byband(d, k)
        y, q = byband(te, k)
        errors.append(abs(x[H].mean() - y[H].mean()))
        mix.append(abs(p - q).sum() / 2)
    return np.mean(errors), np.mean(mix)


def main():
    global methods
    methods = list(json.loads((L / "fitted.json").read_text()))
    ty = target(te)
    real = codes(te)
    rr = parts(te)
    ref = byocc(te[rr["type2"]])
    z = real[rr["type2"]]
    rfreq = te[rr["type2"]].occupation.value_counts(normalize=True)
    runs = []
    long = []
    bands = details(te, "actual", -1)
    aux = []
    stored = {}
    hashes = []
    yhat = model(obs)
    for g, b in rr.items():
        aux.append(
            dict(
                group=g,
                auc=roc_auc_score(ty[b], yhat[b]),
                f1=f1_score(ty[b], yhat[b] >= 0.5),
            )
        )
    pd.DataFrame(aux).to_csv(L / "observed_classifier.csv", index=False)
    oHash = pd.util.hash_pandas_object(obs, index=False)
    for seed in SEEDS:
        fixed = None
        cache = {}
        for m in methods:
            path = T / f"{m}_{seed}.csv"
            d = pd.read_csv(path)
            sm = parts(d)
            assert (
                d.shape == (10000, 13)
                and list(d.columns) == COLS
                and not d.isna().any().any()
                and valid(d).all()
            )
            assert [int(x.sum()) for x in sm.values()] == [10000, 8849, 485, 666]
            if fixed is None:
                fixed = d[~sm["type2"]]
                age = d.age.copy()
            assert fixed.equals(d[~sm["type2"]]) and d.age.equals(age)
            x = codes(d)
            pred = model(d)
            tail = d[sm["type2"]]
            stored[(m, seed)] = x[sm["type2"]]
            hashes.append([path.name, sha(path)])
            bands += details(tail, m, seed)
            trenderr, mix = trend(tail)
            for g, a in sm.items():
                b = rr[g]
                ps = distances(x[a], real[b])
                diff = np.mean(list(ps.values()))
                if g in ("overall", "type1", "type2"):
                    if g != "type1" or g not in cache:
                        cache[g] = c2st(x[a], real[b])
                long.extend(
                    [
                        dict(method=m, seed=seed, group=g, pair=k, tvd=v)
                        for k, v in ps.items()
                    ]
                )
                entry = dict(
                    method=m,
                    seed=seed,
                    group=g,
                    rows=a.sum(),
                    pair=diff,
                    keep=(ps["education~occupation"] + ps["education~sex"]) / 2,
                    auc=roc_auc_score(ty[b], pred[b]),
                    f1=f1_score(ty[b], pred[b] >= 0.5),
                    c2st=cache.get(g, np.nan),
                    invalid=int((~valid(d[a])).sum()),
                    duplicates=int(d[a].duplicated().sum()),
                    exact_obs=pd.util.hash_pandas_object(d[a], index=False)
                    .isin(oHash)
                    .sum(),
                    rare_coverage=len(set(rare(d[a])) & rset) / len(rset),
                    income=target(d[a]).mean(),
                )
                if g == "type2":
                    ma = byocc(tail)
                    gap = abs(ma - ref)
                    miss = rfreq[~rfreq.index.isin(ma.index)].sum()
                    entry.update(
                        trend=trenderr,
                        mix=mix,
                        occupation_mae=(gap * rfreq).sum() / (1 - miss),
                        occupation_missing_mass=miss,
                        hours=tail[H].mean(),
                        short=freq(tail)[0],
                        long=freq(tail)[2],
                        high50=feat(
                            tail, dict(measure="overtime", group="high")
                        ).mean(),
                        low20=feat(tail, dict(measure="veryshort", group="low")).mean(),
                    )
                runs.append(entry)
            print(seed, m, round(runs[-1]["pair"], 5), flush=True)
    pd.DataFrame(hashes, columns=["name", "sha256"]).to_csv(
        L / "hashes.csv", index=False
    )
    pd.DataFrame(bands).to_csv(L / "bands.csv", index=False)
    pd.DataFrame(long).to_csv(L / "pairs.csv", index=False)
    s = pd.DataFrame(runs)
    s.to_csv(L / "metrics.csv", index=False)
    avg = s.drop(columns=["seed"]).groupby(["group", "method"]).mean()
    avg.to_csv(L / "mean.csv")
    s.drop(columns=["seed"]).groupby(["group", "method"]).std().to_csv(L / "sd.csv")
    print(avg.loc["type2"].round(5).T.to_string(), flush=True)
    bootstrap(z, stored)


def bootstrap(z, stored):
    # Paired resampling of real Type 2 within its three 5-year bands.
    rng = np.random.default_rng(1214)
    ages0 = z[:, 0]
    indices = [np.where(ages0 == a)[0] for a in np.unique(ages0)]
    assert sorted(map(len, indices)) == [97, 202, 353]
    ids = np.hstack(
        [rng.choice(ids, size=(2000, len(ids)), replace=True) for ids in indices]
    )
    boot = np.zeros((len(methods), 2000))
    mix = np.zeros_like(boot)
    keep = np.zeros_like(boot)
    for i, j in pairs:
        count = K[i] * K[j]
        cells = z[:, i] * K[j] + z[:, j]
        real = np.bincount(
            (cells[ids] + count * np.arange(2000)[:, None]).ravel(),
            minlength=2000 * count,
        ).reshape(2000, count) / len(z)
        for h, m in enumerate(methods):
            synth = np.array([hist(stored[m, s], i, j) for s in SEEDS])
            # Only nonempty cells contribute
            use = (real.max(0) + synth.max(0)) > 0
            v = sum(abs(real[:, use] - row[use]).sum(1) for row in synth) / (
                2 * len(SEEDS)
            )
            boot[h] += v / len(pairs)
            if (i, j) in [(2, 4), (2, 7)]:
                keep[h] += v / 2
            if (i, j) == (0, 10):
                for a in np.unique(ages0):
                    part = slice(a * K[j], (a + 1) * K[j])
                    u = real[:, part]
                    w = synth[:, part]
                    mix[h] += sum(
                        abs(u / u.sum(1, keepdims=True) - row / row.sum()).sum(1)
                        for row in w
                    ) / (6 * len(SEEDS))
    res = []
    for k, mat in [("pair", boot), ("mix", mix), ("keep", keep)]:
        for i, m in enumerate(methods):
            if m == "S2":
                continue
            diff = mat[methods.index("S2")] - mat[i]
            res.append(
                dict(
                    metric=k,
                    comparator=m,
                    lower=np.quantile(diff, 0.025),
                    upper=np.quantile(diff, 0.975),
                )
            )
    pd.DataFrame(res).to_csv(L / "bootstrap.csv", index=False)
    print(pd.DataFrame(res).to_string(index=False))


if __name__ == "__main__":
    main()
