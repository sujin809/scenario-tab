from v2.setup_data import *
from scipy.spatial import cKDTree
import re

for name in ["adult", "default"]:
    meta, t, e, h, axis, high, o = setup(name)
    spec = json.load(open(o / "design.json"))
    valid = h[h[spec["group"]].isin(spec["groups"])]
    pairs = []
    for c in t:
        if column_types(t)[c] != "cat":
            continue
        mat = re.fullmatch(r"(.*?)(\d+)", c)
        if mat:
            pairs.append((mat[1], int(mat[2]), c))
    keys = [
        (a, b)
        for (x, _, a), (y, _, b) in zip(sorted(pairs), sorted(pairs)[1:])
        if x == y
    ]
    seen = [set(zip(t[i], t[j])) for i, j in keys]

    def unseen(d):
        if not keys:
            return None
        return np.logical_or.reduce(
            [[v not in z for v in zip(d[i], d[j])] for (i, j), z in zip(keys, seen)]
        ).mean()

    rows = []
    for k in ["T1", "T2", "T3", "Base"]:
        for s in seeds:
            x = pd.read_csv(o / f"tables/{k}_{s}.csv")
            assert not x.isna().any().any() and x.columns.tolist() == list(t)
            assert all(x[c].isin(t[c]).all() for c in t if c != axis)
            if k in ["T3", "Base"]:
                assert x[axis].gt(t[axis].max()).all() and x[axis].le(high).all()
            else:
                assert x[axis].isin(t[axis]).all()
            rows.append(
                dict(
                    method=k,
                    seed=s,
                    new_transition=unseen(x),
                    positive=x[meta["target"]]
                    .eq(sorted(t[meta["target"]].unique())[-1])
                    .mean(),
                )
            )
    pd.DataFrame(rows).to_csv(o / "audit.csv", index=False)
    print(
        name,
        keys,
        unseen(e),
        unseen(valid),
        pd.DataFrame(rows).groupby("method").mean(),
    )
    a, b, c = np.split(pd.read_csv(o / "points.csv")[["x", "y"]].values, 3)
    rates = {}
    for k, x, y in [("1-2", a, b), ("2-1", b, a), ("2-3", b, c), ("3-2", c, b)]:
        rates[k] = float(
            np.mean(cKDTree(y).query(x)[0] <= cKDTree(x).query(x, k=6)[0][:, 5])
        )
    print(rates)
    json.dump(
        dict(
            coverage=rates,
            adjacent=keys,
            test_unseen=unseen(e),
            tail_unseen=unseen(valid),
        ),
        open(o / "diagnostics.json", "w"),
        indent=2,
    )
