from adult.run import *
from sjds.evaluate import pair_tvd

tr = train[train.age <= 67]


def disc(d):
    z = d.astype(str)
    z.age = pd.cut(d.age, [0, 24, 34, 44, 54, 59, 62, 67, 71, 75, 100]).astype(str)
    z["hours-per-week"] = pd.cut(
        d["hours-per-week"], [0, 19, 34, 39, 40, 49, 168]
    ).astype(str)
    for c in ["capital-gain", "capital-loss"]:
        z[c] = (d[c] > 0).astype(str)
    return z


rows = []


def logical(x):
    spouse = x["marital-status"].isin(["Married-civ-spouse", "Married-AF-spouse"])
    return int(
        (x.relationship.eq("Husband") & (~spouse | x.sex.ne("Male"))).sum()
    ), int((x.relationship.eq("Not-in-family") & spouse).sum())


for seed in seeds:
    orig = pd.read_csv(out / f"tables/Combined_{seed}.csv")
    older = train[
        train.age.between(68, 75) & train.relationship.isin(groups) & ~forbidden(train)
    ]
    actual = pd.concat(
        [older[older.relationship == g].sample(50, random_state=seed) for g in groups]
    )
    for method in variants:
        d = pd.read_csv(base / f"tables/{method}_{seed}.csv")
        a = orig[orig.age <= 67]
        b = pd.concat(
            [d[d.relationship == g].sample(50, random_state=seed) for g in groups]
        )
        result = pd.concat([a, b]).sample(frac=1, random_state=seed)
        assert len(result) == len(d) == 10000 and d.age.between(68, 75).all()
        assert d.relationship.value_counts().to_dict() == {g: 5000 for g in groups}
        assert (
            not violations(result, meta["rules"]).any()
            and not forbidden(d).any()
            and forbidden(result).sum() == 100
        )
        assert not violations(d, meta["rules"]).any() and len(d.merge(tr)) == 0
        if method == "F4":
            result.to_csv(base / f"tables/Mixed_{seed}.csv", index=False)
        rows.append(
            dict(
                method=method,
                seed=seed,
                t3_subsample_tvd=pair_tvd(disc(b), disc(actual), cols),
                swap_tvd=pair_tvd(disc(result), disc(pd.concat([a, actual])), cols),
                mixture_age_excluded=result.drop(columns="age")
                .merge(tr.drop(columns="age").drop_duplicates())
                .shape[0]
                / 10000,
                mixture_full_match=len(result.merge(tr.drop_duplicates())) / 10000,
                **profile(result),
            )
        )
print(pd.DataFrame(rows).groupby("method").mean().T.round(5))
pd.DataFrame(rows).to_csv(base / "mix_checks.csv", index=False)
for t in [test, train]:
    for g in groups:
        r = t[t.age.between(68, 75) & t.relationship.eq(g) & ~forbidden(t)]
        print(
            g,
            len(r),
            len(r.drop(columns="age").merge(tr.drop(columns="age").drop_duplicates()))
            / len(r),
            profile(r),
        )
