from v2.setup_data import *

rows = []
for d in ["adult", "default"]:
    meta, t, e, h, c, b, o = setup(d)
    spec = json.load(open(o / "design.json"))
    g = spec["group"]
    core = spec["core"]
    y = meta["target"]
    pos = sorted(t[y].unique())[-1]
    for group in spec["groups"]:
        for k in ["Real", "T3"]:
            x = (
                h
                if k == "Real"
                else pd.concat([pd.read_csv(o / f"tables/T3_{s}.csv") for s in seeds])
            )
            a = x[x[g] == group]
            rows.append(
                dict(
                    dataset=d,
                    group=group,
                    method=k,
                    n=len(a),
                    positive=a[y].eq(pos).mean(),
                    core_mean=a[core].mean(),
                    axis_mean=a[c].mean(),
                )
            )
df = pd.DataFrame(rows)
df.to_csv("v2/Type3_groups.csv", index=False)
print(df.to_string(index=False))
print(df.groupby(["dataset", "method"]).mean(numeric_only=True))
