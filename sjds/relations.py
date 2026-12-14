import pandas as pd

from .core import L, T, split
from .sampling import H


def rel(d):
    h = d[H]
    pro = d.occupation.isin(["Prof-specialty", "Exec-managerial"])
    hi = d.income.eq(">50K")
    return dict(
        age_hours=h[d.age >= 71].mean() - h[d.age <= 65].mean(),
        hours_income=hi[h > 40].mean() - hi[h <= 40].mean(),
        occupation_hours=h[pro].mean() - h[~pro].mean(),
    )


def group(d):
    return rel(d[d.age > 60])


def main():
    q = [dict(method="actual", seed=-1, **group(split(True)))]
    for p in sorted(T / f for f in pd.read_csv(L / "hashes.csv").name):
        m, s = p.stem.split("_")
        q.append(dict(method=m, seed=int(s), **group(pd.read_csv(p))))
    z = pd.DataFrame(q)
    z.to_csv(L / "relation_direction.csv", index=False)
    print(z.groupby("method").mean())
