from adult.type3 import *
from sjds.profile import nmi
from sjds.common import load
from sjds.profile import build_card
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
base = Path("adult")
fixed = ["age", "relationship", "income", "hours-per-week"]
rest = [c for c in cols if c not in fixed]
variants = ["Base", "F1", "F2", "F3", "F4", "F5"]


def state(x):
    return np.digitize(x["hours-per-week"], [20, 35, 50])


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
        reject = violations(x, meta["rules"]) | forbidden(x)
        bad += reject.sum()
        out.append(x[~reject])
        idx = x.index[reject]
        if not len(idx):
            break
    y = pd.concat(out).sort_index()
    assert y[fixed].equals(proto[fixed])
    return y, bad


def main():
    (base / "tables").mkdir(exist_ok=True)
    rows = []
    for cutoff in [43, 51, 59, 67]:
        tr = train[train.age <= cutoff]
        v = tr.drop(columns="age").value_counts()
        z = tr[
            tr.age.between(cutoff - 14, cutoff)
            & tr.relationship.isin(groups)
            & ~violations(tr, meta["rules"])
            & ~forbidden(tr)
        ].reset_index(drop=True)
        models = {}
        orders = {}
        for m, n in zip(variants[1:5], [5, 50, 100, 50]):
            models[m], orders[m] = fitcart(z, n, m == "F4")
        print(cutoff, len(z), orders["F4"], flush=True)
        (base / f"orders{cutoff}.json").write_text(json.dumps(orders))
        make = [build(tr, cutoff, g) for g in groups]

        def ref(t, g):
            return t[
                t.age.between(cutoff + 1, cutoff + 8)
                & t.relationship.eq(g)
                & ~forbidden(t)
            ]

        for seed in seeds:
            proto = pd.concat(
                [f("trend", seed + i * 100, 5000) for i, f in enumerate(make)],
                ignore_index=True,
            )
            if cutoff == 67:
                assert (
                    proto.sample(frac=1, random_state=seed)
                    .reset_index(drop=True)
                    .equals(pd.read_csv(out / f"tables/Trend_{seed}.csv"))
                )
            for m in variants:
                y, bad = sample(proto, models, m, seed)
                assert (
                    len(y) == 10000
                    and not forbidden(y).any()
                    and not violations(y, meta["rules"]).any()
                )
                assert all(y[i].isin(tr[i]).all() for i in cols if i != "age")
                if cutoff == 67:
                    y.sample(frac=1, random_state=seed).to_csv(
                        base / f"tables/{m}_{seed}.csv", index=False
                    )
                for g in groups:
                    x = y[y.relationship == g]
                    r = ref(train, g)
                    q = v.reindex(
                        pd.MultiIndex.from_frame(x.drop(columns="age")), fill_value=0
                    )
                    rows.append(
                        dict(
                            cut=cutoff,
                            method=m,
                            seed=seed,
                            group=g,
                            n_ref=len(r),
                            tvd=pair(x, r, tr),
                            test_tvd=pair(x, ref(test, g), tr)
                            if cutoff == 67
                            else np.nan,
                            unique=len(x.drop_duplicates()) / len(x),
                            match=(q > 0).mean(),
                            singleton=(q == 1).mean(),
                            reject=bad / (10000 + bad),
                            hours=x["hours-per-week"].mean(),
                            hours_real=r["hours-per-week"].mean(),
                            short=(x["hours-per-week"] < 35).mean(),
                            income=x.income.eq(">50K").mean(),
                        )
                    )
        df = pd.DataFrame(rows)
        df.to_csv(base / "metrics.csv", index=False)
        print(
            df[df.cut == cutoff]
            .groupby("method")[
                ["tvd", "test_tvd", "unique", "match", "singleton", "reject"]
            ]
            .mean(),
            flush=True,
        )


if __name__ == "__main__":
    main()
