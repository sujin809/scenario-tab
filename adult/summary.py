from adult.run import *

d = pd.read_csv(base / "metrics.csv")
v = d[d.cut < 67].groupby("method").tvd.mean()
a = (
    d[d.cut == 67]
    .groupby("method")[["tvd", "test_tvd", "unique", "match", "singleton", "reject"]]
    .mean()
)
a["validation_tvd"] = v
print(a.round(5).to_string())
print(d[d.cut == 67].groupby(["group", "method"]).tvd.mean())
a.to_csv(base / "Adult_F1_F5.csv")
