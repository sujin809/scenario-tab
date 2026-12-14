import json

import numpy as np
import pandas as pd

from .core import (
    L,
    T,
    ages,
    freq,
    predict,
    proj,
    rows,
    sha,
)
from .evaluate import K, codes, hist, obs, rare, rset, te
from .sampling import SEEDS, H, band_counts, sample_blocks, valid


def main():
    methods = list(json.loads((L / "fitted.json").read_text()))

    s = pd.read_csv(L / "mean.csv")
    x = s[s.group == "type2"].set_index("method")[["pair", "mix", "keep", "trend"]]
    print(x.loc["S2"] - x.loc["B2"])
    print((1 - x.loc["S2"] / x.loc["B2"]) * 100)
    b = pd.read_csv(L / "bands.csv")
    print("empty", b["mean"].isna().sum())
    print(
        s[s.group == "overall"][["method", "auc", "f1", "c2st"]].to_string(index=False)
    )
    g = pd.read_csv(L / "pairs.csv")
    print(
        g[
            (g.group == "type2")
            & g.pair.isin(
                [
                    "education~occupation",
                    "education~sex",
                    "age~hours-per-week",
                    "hours-per-week~income",
                    "occupation~hours-per-week",
                ]
            )
        ]
        .pivot_table(index="pair", columns="method", values="tvd")
        .round(6)
        .to_string()
    )
    e = pd.read_csv(L / "metrics.csv")
    ss = e[e.group == "type2"].pivot(
        index="seed", columns="method", values=["pair", "mix", "keep", "trend"]
    )
    diff = pd.DataFrame(
        {
            f"{k}_S2_minus_{m}": ss[k]["S2"] - ss[k][m]
            for k in ["pair", "mix", "keep", "trend"]
            for m in methods[:-1]
        }
    )
    diff.to_csv(L / "paired.csv")
    print(diff.filter(like="B2").to_string())
    # Conditional on the same real observations, compute pre-draw errors of retained pairs.
    obs10 = rows(obs, 60)
    ref = obs[obs.relationship.eq("Husband") & obs.age.between(37, 50)]
    final = json.loads((L / "fitted.json").read_text())
    cnt = np.bincount(band_counts(ages(60), proj(obs10, 60)[0], 666))[61:]
    out = []
    gate = []
    truth = codes(te[te.age > 60])
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for name, src, n in [
            ("observed", obs, 20000),
            ("type1", ref, 5000),
            ("type2", obs10[obs10.age > 55], 24000),
        ]:
            raw = sample_blocks(src, n, rng)
            pool = raw[valid(raw)].reset_index(drop=True)
            gate.append(
                dict(
                    seed=seed,
                    stage=name,
                    invalid=(~valid(raw)).sum(),
                    before=len(raw),
                    after=len(pool),
                    rare_before=len(set(rare(raw)) & rset),
                    rare_after=len(set(rare(pool)) & rset),
                    before_mean=raw[H].mean(),
                    after_mean=pool[H].mean(),
                    before_short=freq(raw)[0],
                    after_short=freq(pool)[0],
                )
            )
        X = codes(pool)
        for m in methods:
            w = cnt @ predict(obs10, 60, pool, m, final[m]) / 666
            ds = []
            for i, j in [(2, 4), (2, 7)]:
                q = np.bincount(
                    X[:, i] * K[j] + X[:, j], weights=w, minlength=K[i] * K[j]
                )
                ds.append(abs(q - hist(truth, i, j)).sum() / 2)
            out.append(
                dict(
                    seed=seed,
                    method=m,
                    keep=np.mean(ds),
                    education_occupation=ds[0],
                    education_sex=ds[1],
                )
            )
    pd.DataFrame(gate).to_csv(L / "gate_audit.csv", index=False)
    pd.DataFrame(out).to_csv(L / "presample_keep.csv", index=False)
    print(pd.DataFrame(out).groupby("method").mean())
    assert len(pd.read_csv(L / "hashes.csv")) == len(SEEDS) * len(methods)
    for name, h in pd.read_csv(L / "hashes.csv").values:
        assert sha(T / name) == h
