"""Constraint checks, conditional block draws, and the mean-trend baseline."""

import numpy as np

COLS = "age workclass education marital-status occupation relationship race sex capital-gain capital-loss hours-per-week native-country income".split()
AGE, H = "age", "hours-per-week"
SEEDS = range(1214, 1219)
BANDS = (61, 66, 71)
N = 10000


def T1(d):
    return d.age.between(42, 45) & d.relationship.eq("Husband")


def valid(d):
    spouse = d["marital-status"].isin(["Married-civ-spouse", "Married-AF-spouse"])
    r = d.relationship
    bad = (
        (r.eq("Wife") & d.sex.ne("Female"))
        | (r.eq("Husband") & d.sex.ne("Male"))
        | (r.isin(["Husband", "Wife"]) & ~spouse)
        | (r.eq("Unmarried") & spouse)
        | (d.workclass.isin(["?", "Never-worked"]) != d.occupation.eq("?"))
        | ((d["capital-gain"] > 0) & (d["capital-loss"] > 0))
    )
    return ~bad


def sample_blocks(src, n, rng):
    """Empirical conditional block sampler, keeping categorical constraints together."""
    src = src.reset_index(drop=True).copy()
    src["band"] = (src.age - 1) // 5
    anchor = rng.integers(len(src), size=n)
    out = src.iloc[anchor].reset_index(drop=True)

    # Draw workload, capital flows, income together using the most detailed supported key.
    def donors(levels):
        ids = np.full(n, -1)
        for keys in levels:
            code = src.groupby(keys, sort=False).ngroup().to_numpy()
            order = np.argsort(code, kind="stable")
            freq = np.bincount(code)
            starts = freq.cumsum() - freq
            g = code[anchor]
            mask = (ids < 0) & (freq[g] >= 8)
            k = g[mask]
            ids[mask] = order[starts[k] + rng.integers(freq[k])]
        assert (ids >= 0).all()
        return ids

    src["constant"] = 1
    ids = donors(
        [
            ["band", "sex", "relationship", "occupation", "education", "workclass"],
            ["band", "sex", "relationship", "occupation", "education"],
            ["band", "sex", "relationship", "occupation"],
            ["band", "sex", "occupation"],
            ["band", "sex", "relationship"],
            ["sex"],
            ["constant"],
        ]
    )
    for c in ["capital-gain", "capital-loss", H, "income"]:
        out[c] = src[c].to_numpy()[ids]
    countries = donors(
        [["race", "education", "sex"], ["race", "education"], ["race"], ["constant"]]
    )
    out["native-country"] = src["native-country"].to_numpy()[countries]
    # Randomize ages within bands without reintroducing the hidden intersection.
    ages = donors(
        [
            ["band", "relationship", "sex", "education"],
            ["band", "relationship"],
            ["band"],
            ["constant"],
        ]
    )
    proposed = src.age.to_numpy()[ages]
    ok = ~(
        (proposed >= 42) & (proposed <= 45) & out.relationship.eq("Husband").to_numpy()
    )
    out.loc[ok, AGE] = proposed[ok]
    out = out[COLS]
    return out


def band_counts(values, p, n):
    raw = p / p.sum() * n
    q = np.floor(raw).astype(int)
    q[np.argsort(-(raw - q), kind="stable")[: n - q.sum()]] += 1
    return np.repeat(values, q)


def mean_weights(h, age, slope):
    if len(h):
        # Minimum relative entropy reweighting to the projected age-band mean.
        goal = h.mean() + (age - 58) * slope
        low, high = -1.0, 1.0
        for _ in range(32):
            beta = (low + high) / 2
            if np.average(h, weights=np.exp(beta * h)) < goal:
                low = beta
            else:
                high = beta
        w = np.exp(beta * h)
    else:
        raise ValueError("Empty candidate pool")
    return w / w.sum()
