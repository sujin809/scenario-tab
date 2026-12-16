from credit.run import *

te = test[test.AGE <= 50]
pairs = list(it.pairwise(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]))
seen = [set(zip(tr[i], tr[j])) for i, j in pairs]


def anomaly(x):
    return np.logical_or.reduce(
        [[v not in s for v in zip(x[i], x[j])] for (i, j), s in zip(pairs, seen)]
    ).mean()


print("test", anomaly(te), "held", anomaly(test[test.AGE.between(51, 58)]))
for k in ["T1", "T2", "Base", "T3"]:
    print(
        k,
        np.mean(
            [
                anomaly(pd.read_csv(out / f"tables/{k}_{seed}.csv"))
                for seed in range(1214, 1219)
            ]
        ),
    )
for c in cards:
    print(
        [mask(tr, dict(p)).sum().item() for p in it.combinations(c.items(), 2)],
        mask(te, c).sum(),
    )
print(
    pd.read_csv(out / "Credit_metrics.csv").groupby("method").pair.agg(["min", "max"])
)
