from credit.run import *
from sjds.evaluate import tstr, exact_copy_rate

te = test[test.AGE <= 50]
ref = test[test.AGE.between(51, 58)]
print(
    "test",
    len(te),
    len(ref),
    ref.SEX.value_counts(),
    type2_masks(te).sum(0),
    flush=True,
)


def score(x, y):
    a, b = disc(x), disc(y)
    for z, d in [(a, x), (b, y)]:
        if d.AGE.min() > 50:
            z["AGE"] = d.AGE.astype(str)
    v = np.column_stack([pd.factorize(pd.concat([a[i], b[i]]))[0] for i in cols])

    def pairs(i, j):
        c = v[:, i] * 100 + v[:, j]
        return (
            0.5
            * abs(
                np.bincount(c[: len(x)], minlength=c.max() + 1) / len(x)
                - np.bincount(c[len(x) :], minlength=c.max() + 1) / len(y)
            ).sum()
        )

    return np.mean([pairs(i, j) for i, j in it.combinations(range(len(cols)), 2)])


def rate(x):
    return x.default.eq("yes").mean()


def check(x, k):
    a = k in ["Base", "T3", "Holdout"]
    m = dict(
        seed=seed,
        method=k,
        n=len(x),
        unique=len(x.drop_duplicates()) / len(x),
        match_no_age=exact_copy_rate(x.drop(columns="AGE"), tr.drop(columns="AGE")),
        copy_rate=exact_copy_rate(x, tr),
        default_rate=rate(x),
        no_use_nonzero_bill=(x.PAY_0.eq("no consumption") & x.BILL_AMT1.ne(0)).mean(),
    )
    if a:
        groups = ["male", "female"]
        sub = lambda x, g: x[x.SEX == g]
        m.update(
            default_balanced=np.mean([rate(sub(x, g)) for g in groups]),
            limit_balanced=np.mean([sub(x, g).LIMIT_BAL.mean() for g in groups]),
        )
        if k != "Holdout":
            m.update(pair=np.mean([score(sub(x, g), sub(ref, g)) for g in groups]))
    elif k != "T2":
        m.update(pair=score(x, te))
        m["auc"], m["f1"] = tstr(disc(x), disc(te), "default", "yes")
    return m


seed = 0
rows = [check(tr, "Train"), check(ref, "Holdout")]
for seed in range(1214, 1219):
    a, b, c, e = [
        pd.read_csv(out / f"tables/{k}_{seed}.csv").astype(tr.dtypes)
        for k in ["T1", "T2", "T3", "Base"]
    ]
    for x in [a, b, c]:
        assert len(x) == 10000 and not x.isna().any().any()
        assert all(x[i].isin(tr[i]).all() for i in cols if i != "AGE")
    assert a.AGE.max() <= 50 and b.AGE.max() <= 50 and c.AGE.between(51, 58).all()
    assert (
        not type2_masks(a).any()
        and not type2_masks(c).any()
        and (type2_masks(b).sum(1) == 1).all()
    )
    assert c[fixed].equals(e[fixed])
    mix = pd.concat(
        [
            x.sample(n, random_state=seed).assign(sjds_type=i)
            for i, (x, n) in enumerate(zip([a, b, c], [9800, 100, 100]), 1)
        ]
    ).sample(frac=1, random_state=seed)
    if seed == 1214:
        mix.to_csv(out / "Credit_Combined_1214.csv", index=False)
    for x, k in zip([a, b, c, e], ["T1", "T2", "T3", "Base"]):
        rows.append(check(x, k))
    pd.DataFrame(rows).to_csv(out / "Credit_metrics.csv", index=False)
    print(seed, flush=True)
print(pd.DataFrame(rows).groupby("method").mean().T.to_string())
