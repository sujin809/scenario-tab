from sjds.common import load
from sjds.profile import build_card
from sjds.evaluate import tstr, exact_copy_rate, pair_tvd
import numpy as np, pandas as pd, json

m, t, e = load("adult")
t = t[t.age <= 67]
e = e[e.age <= 67]
disc = build_card(t, m)[1]


def res(x):
    return [
        pair_tvd(disc(x), disc(e), list(e)),
        *tstr(disc(x), disc(e), "income", ">50K"),
        exact_copy_rate(x, t),
    ]


rows = [{"source": "train", "seed": 0, "values": res(t)}]
for seed in range(1214, 1219):
    x = pd.read_csv(f"adult/tables/T1_{seed}.csv")
    rows.append({"source": "D", "seed": seed, "values": res(x)})
metrics = pd.DataFrame(
    [[r["source"], r["seed"], *r["values"]] for r in rows],
    columns=["source", "seed", "pair_tvd", "auc", "f1", "copy_rate"],
)
metrics.to_csv("adult/Type1_metrics.csv", index=False)
print(metrics.groupby("source").mean().drop(columns="seed"))
for card in json.load(open("adult/cards.json")):
    d = card["conditions"]
    counts = [int((x[list(d)] == pd.Series(d)).all(axis=1).sum()) for x in (t, e)]
    assert counts[0] == 0
    print(d, "train / test", counts)
