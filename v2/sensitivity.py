from v2.setup_data import *
from sjds.evaluate import pair_tvd, tstr, c2st

rows = []
for name in ["adult", "default"]:
    m, t, e, _, _, _, o = setup(name)
    disc = Discretizer(t, column_types(t))
    y = disc(e)
    for k in ["CTGAN", "TVAE"]:
        for s in seeds:
            x = pd.read_csv(o / f"tables/{k}_{s}.csv")
            for c in x.select_dtypes(include="number"):
                x[c] = x[c].clip(t[c].min(), t[c].max())
            z = disc(x)
            auc, f1 = tstr(z, y, m["target"], sorted(t[m["target"]].unique())[-1])
            rows.append(
                dict(
                    dataset=name,
                    method=k,
                    seed=s,
                    pair=pair_tvd(z, y, list(t)),
                    auc=auc,
                    f1=f1,
                    c2st=c2st(z.sample(len(e), random_state=s), y),
                )
            )
        print(pd.DataFrame(rows).groupby(["dataset", "method"]).mean(), flush=True)
pd.DataFrame(rows).to_csv("v2/clipped.csv", index=False)
