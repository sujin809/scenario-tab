import json

import numpy as np
import pandas as pd

from .core import (
    L,
    ages,
    feat,
    grp,
    predict,
    proj,
    rows,
)
from .evaluate import K, byband, codes, hist, obs, pairs, te, vocab
from .sampling import AGE, SEEDS, H, band_counts, sample_blocks, valid


def main():
    methods = list(json.loads((L / "fitted.json").read_text()))

    final = json.loads((L / "fitted.json").read_text())
    d = rows(obs, 60)
    ref = obs[obs.relationship.eq("Husband") & obs.age.between(37, 50)]
    edge = d[d.age > 55]
    real = te[te.age > 60]
    y = codes(real)
    pr = proj(d, 60)[0]
    alloc = band_counts(ages(60), pr, 666)
    cnt = np.bincount(alloc)[61:]
    out = []
    bands = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for src, n in [(obs, 20000), (ref, 5000), (edge, 24000)]:
            raw = sample_blocks(src, n, rng)
            pool = raw[valid(raw)].reset_index(drop=True)
        X = codes(pool)
        for m in methods:
            w = predict(d, 60, pool, m, final[m])
            mass = (w * cnt[:, None] / 666).reshape(3, 5, -1).sum(1)
            total = mass.sum(0)
            pdist = []
            for i, j in pairs:
                counts = np.zeros(K[i] * K[j])
                if i == 0:
                    for k in range(3):
                        b = vocab[AGE][str(12 + k)]
                        counts[b * K[j] : (b + 1) * K[j]] = np.bincount(
                            X[:, j], weights=mass[k], minlength=K[j]
                        )
                else:
                    counts = np.bincount(
                        X[:, i] * K[j] + X[:, j], weights=total, minlength=K[i] * K[j]
                    )
                pdist.append(abs(hist(y, i, j) - counts).sum() / 2)
            mix = []
            trend = []
            for k in range(3):
                age = 61 + 5 * k
                v, q = byband(real, age)
                z = mass[k] / mass[k].sum()
                p = z @ np.eye(3)[grp(pool)]
                h = z @ pool[H].values
                bands.append(
                    dict(
                        seed=seed,
                        method=m,
                        low=age,
                        mean=h,
                        short=p[0],
                        middle=p[1],
                        long=p[2],
                    )
                )
                mix.append(abs(p - q).sum() / 2)
                trend.append(abs(h - v[H].mean()))
            out.append(
                dict(
                    seed=seed,
                    method=m,
                    pair=np.mean(pdist),
                    mix=np.mean(mix),
                    trend=np.mean(trend),
                    high50=total @ feat(pool, dict(measure="overtime", group="high")),
                    low20=total @ feat(pool, dict(measure="veryshort", group="low")),
                )
            )
    print(pd.DataFrame(out).groupby("method").mean().round(6))
    pd.DataFrame(out).to_csv(L / "presample.csv", index=False)
    pd.DataFrame(bands).to_csv(L / "presample_bands.csv", index=False)
    print("actual", [(f, feat(real, f).mean()) for f in final["S2"]["features"]])
