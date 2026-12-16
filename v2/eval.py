from v2.setup_data import *
from sjds.evaluate import c2st, tstr, exact_copy_rate
from sjds.sampler import CARTSynth
import itertools as it, sys

name = sys.argv[1]
meta, t, e, h, axis, high, o = setup(name)
design = json.load(open(o / "design.json"))
group = design["group"]
groups = design["groups"]
target = meta["target"]
pos = sorted(t[target].unique())[-1]
disc = Discretizer(t, column_types(t))


def pair(a, b, tail=False):
    x, y = disc(a), disc(b)
    if tail:
        x[axis] = a[axis].astype(str)
        y[axis] = b[axis].astype(str)
    v = np.column_stack([pd.factorize(pd.concat([x[c], y[c]]))[0] for c in x])
    tv = []
    for i, j in it.combinations(range(v.shape[1]), 2):
        z = v[:, i] * (v[:, j].max() + 1) + v[:, j]
        tv.append(
            0.5
            * np.abs(
                np.bincount(
                    z,
                    weights=np.r_[
                        np.full(len(a), 1 / len(a)), np.full(len(b), -1 / len(b))
                    ],
                )
            ).sum()
        )
    return np.mean(tv)


def mask(x):
    return np.column_stack(
        [(x[list(c)] == pd.Series(c)).all(axis=1) for c in design["type2"]]
    )


def read(k, s):
    return pd.read_csv(o / f"tables/{k}_{s}.csv").astype(t.dtypes)


def match(x):
    return exact_copy_rate(x.drop(columns=axis), t.drop(columns=axis))


def tv3(x):
    return np.mean([pair(x[x[group] == g], h[h[group] == g], True) for g in groups])


if len(sys.argv) == 2:
    assert not mask(t).any()
    print("observed", mask(e).sum(0), len(h), h[group].value_counts(), flush=True)
    info = []
    for s in seeds:
        a, b, c, base = [read(k, s) for k in ["T1", "T2", "T3", "Base"]]
        assert all(
            len(x) == 10000 and not violations(x, meta["rules"]).any()
            for x in [a, b, c]
        )
        assert not mask(a).any() and not mask(c).any() and (mask(b).sum(1) == 1).all()
        assert all(b[k].isin(t[k]).all() for k in t)
        assert c[axis].between(t[axis].max() + 1, high).all()
        mix = pd.concat(
            [
                x.sample(n, random_state=s).assign(sjds_type=i)
                for i, (x, n) in enumerate(zip([a, b, c], [9800, 100, 100]), 1)
            ]
        ).sample(frac=1, random_state=s)
        assert mask(mix).sum() == 100 and (mix[axis] > t[axis].max()).sum() == 100
        if s == 1214:
            mix.to_csv(o / "mixed.csv", index=False)
        info.append(
            dict(
                seed=s,
                t2_unique=len(b.drop_duplicates()) / len(b),
                t2_found=int((mask(e).sum(0) > 0).sum()),
                t2_test_rows=int(mask(e).sum()),
                t3_n=int(h[group].isin(groups).sum()),
                base_tvd=tv3(base),
                t3_tvd=tv3(c),
                base_unique=len(base.drop_duplicates()) / len(base),
                t3_unique=len(c.drop_duplicates()) / len(c),
                t3_match=match(c),
            )
        )
    pd.DataFrame(info).to_csv(o / "checks.csv", index=False)
    print(pd.DataFrame(info).mean(), flush=True)
    cart = CARTSynth().fit(t, np.repeat("all", len(t)))
    methods = ["Real", "T1", "CART", "TVAE"]
else:
    methods = sys.argv[2:]
for method in methods:
    rows = []
    for s in seeds:
        if method == "Real":
            x = t.sample(10000, random_state=s)
        elif method == "CART":
            x = cart.sample("all", 10000, np.random.default_rng(s))
        else:
            if method in ["CTGAN", "TVAE"]:
                assert pd.read_csv(o / f"{method}_loss.csv")["Epoch"].nunique() == 100
            x = read(method, s)
        A, B = disc(x), disc(e)
        auc, f1 = tstr(A, B, target, pos)
        rows.append(
            dict(
                dataset=name,
                method=method,
                seed=s,
                pair=pair(x, e),
                c2st=c2st(A.sample(len(e), random_state=s), B),
                auc=auc,
                f1=f1,
                copy=exact_copy_rate(x, t),
                rules=violations(x, meta["rules"]).mean() if meta["rules"] else np.nan,
                outside=(x[axis] > t[axis].max()).mean(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(o / f"{method}_metrics.csv", index=False)
    print(method, df.mean(numeric_only=True).round(5).to_dict(), flush=True)
