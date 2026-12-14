import json

import numpy as np
import pandas as pd

from .core import (
    L,
    ages,
    grp,
    predict,
    proj,
    rows,
)
from .evaluate import K, byband, codes, hist, obs, pairs, te, vocab
from .sampling import AGE, SEEDS, H, band_counts, sample_blocks, valid


def main():
    """Post hoc paired resampling of indices only. No refits, no stored extra tables."""

    d = rows(obs, 60)
    ref = obs[obs.relationship.eq("Husband") & obs.age.between(37, 50)]
    final = json.loads((L / "fitted.json").read_text())
    alloc = band_counts(ages(60), proj(d, 60)[0], 666)
    real = te[te.age > 60]
    truth = codes(real)
    out = []
    N = 200
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for src, n in [(obs, 20000), (ref, 5000), (d[d.age > 55], 24000)]:
            raw = sample_blocks(src, n, rng)
            pool = raw[valid(raw)].reset_index(drop=True)
        X = codes(pool)
        u = np.random.default_rng(seed + 80000).random((N, len(alloc)))
        for m in ["B2", "S1", "S2"]:
            w = predict(d, 60, pool, m, final[m])
            ix = np.empty_like(u, dtype=int)
            for i, a in enumerate(ages(60)):
                mask = alloc == a
                ix[:, mask] = np.searchsorted(w[i].cumsum(), u[:, mask]).clip(
                    max=len(pool) - 1
                )
            z = X[ix]
            z[:, :, 0] = [vocab[AGE][str((a - 1) // 5)] for a in alloc]
            pair = np.zeros(N)
            keep = np.zeros(N)
            mix = np.zeros(N)
            trend = np.zeros(N)
            for i, j in pairs:
                n = K[i] * K[j]
                cells = z[:, :, i] * K[j] + z[:, :, j]
                r = np.bincount(
                    (cells + n * np.arange(N)[:, None]).ravel(), minlength=N * n
                ).reshape(N, n) / len(alloc)
                err = abs(r - hist(truth, i, j)).sum(1) / 2
                pair += err / 78
                if (i, j) in [(2, 4), (2, 7)]:
                    keep += err / 2
            for k in [61, 66, 71]:
                mask = (alloc >= k) & (alloc <= k + 4)
                v, q = byband(real, k)
                trend += abs(pool[H].values[ix[:, mask]].mean(1) - v[H].mean()) / 3
                mix += abs(np.eye(3)[grp(pool)[ix[:, mask]]].mean(1) - q).sum(1) / 6
            out.extend(
                [
                    dict(
                        seed=seed,
                        iteration=i,
                        method=m,
                        pair=pair[i],
                        mix=mix[i],
                        trend=trend[i],
                        keep=keep[i],
                    )
                    for i in range(N)
                ]
            )
    s = pd.DataFrame(out)
    s.to_csv(L / "draw_diagnostic.csv", index=False)
    print(s.groupby("method")[["pair", "mix", "trend", "keep"]].mean())
    t = s.groupby(["method", "iteration"])[["pair", "mix", "trend", "keep"]].mean()
    delta = t.loc["S2"] - t.loc["B2"]
    print(delta.quantile([0.025, 0.50, 0.975]))
    print("keep over .01 rate", (delta.keep > 0.01).mean())
