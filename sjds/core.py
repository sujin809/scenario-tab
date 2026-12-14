"""Split data, project conditional profiles and calibrate age-specific exponential tilts."""

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

from .paths import DATA, DIGEST, output
from .sampling import COLS, T1, H, mean_weights

L = output("adult")
T = output("tables")
cuts = [31, 36, 55, 60]
methods = ["B0", "B1", "B2", "H2", "S1", "S2"]
pens = [0.1, 1.0, 10.0, None]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def split(eval_only=False):
    p = DATA
    assert sha(p) == DIGEST
    ids = np.random.default_rng(0).permutation(48842)
    assert not np.intersect1d(ids[:39073], ids[39073:]).size
    d = (
        pd.read_csv(p, header=None, skipinitialspace=True)
        .iloc[ids[39073:] if eval_only else ids[:39073]]
        .drop(columns=[2, 4])
    )
    d.columns = COLS
    d = d[d.age <= 75]
    if eval_only:
        assert len(d) == 9703 and T1(d).sum() == 469 and (d.age > 60).sum() == 652
        return d.reset_index(drop=True)
    o = d[~T1(d) & (d.age <= 60)].reset_index(drop=True)
    assert (
        len(o) == 34303
        and o.age.max() == 60
        and not T1(o).any()
        and o.age.between(42, 45).any()
        and o.relationship.eq("Husband").any()
    )
    return o


def rows(d, c):
    return d[d.age.between(c - 9, c)].reset_index(drop=True)


def grp(d):
    return np.digitize(d[H].values, [35, 41])


def freq(d):
    return np.bincount(grp(d), minlength=3) / len(d)


def ages(c):
    return np.arange(c + 1, c + (16 if c == 60 else 6))


def proj(d, c):
    """Fit age counts and log ratios relative to 35–40 hours on ten observed ages."""
    a = np.arange(c - 9, c + 1)
    n = np.array([np.bincount(grp(d[d.age == j]), minlength=3) for j in a])
    assert n.sum() == len(d)
    tot = n.sum(1)
    logodds = np.log((n + 0.5) / (n[:, 1:2] + 0.5))
    z = np.polyval(np.polyfit(a, np.log(tot), 1), ages(c))
    probs = softmax(z)
    pred = np.stack(
        [
            np.polyval(np.polyfit(a, term, 1, w=np.sqrt(tot)), ages(c))
            for term in logodds.T
        ],
        1,
    )
    return probs, softmax(pred, axis=1)


def feat(d, f):
    h = d[H].to_numpy(float)
    pro = d.occupation.isin(["Prof-specialty", "Exec-managerial"]).to_numpy()
    cond = {
        "all": np.ones(len(d), bool),
        "pro": pro,
        "other": ~pro,
        "high": d.income.eq(">50K").to_numpy(),
        "low": d.income.ne(">50K").to_numpy(),
        "male": d.sex.eq("Male").to_numpy(),
        "female": d.sex.eq("Female").to_numpy(),
    }
    val = {
        "hours": h,
        "short": h < 35,
        "middle": (h >= 35) & (h <= 40),
        "long": h > 40,
        "forty": h == 40,
        "veryshort": h < 20,
        "overtime": h >= 50,
    }
    return val[f["measure"]].astype(float) * cond[f["group"]]


human = [dict(measure=k, group="all", direction="fit") for k in ["short", "long"]]


def getf(d, fs):
    accepted = []
    errors = []
    v = []
    for f in fs[:2]:
        try:
            x = feat(d, f)
            assert f["direction"] in ["up", "down", "fit"]
            assert x.std() > 1e-8 and (
                not v or abs(np.corrcoef(x, v[0])[0, 1]) < 0.999999
            )
            v.append(x)
            accepted.append(f)
        except (KeyError, TypeError, AssertionError):
            errors.append(f)
    return accepted, errors


def base(d, p):
    g = grp(d)
    n = np.bincount(g, minlength=3)
    assert n.min() > 0
    return p[:, g] / n[g]


def transforms(d, fs):
    return np.stack([feat(d, f) for f in fs], axis=1)


def fit(d, c, fs, pen):
    """Fit penalized moment targets, clipping changes that contradict the proposal."""
    # The boundary distances are scaled to five years. Fix scales before sampling.
    e = d[d.age > c - 5]
    _, p = proj(d, c)
    if not fs or pen is None:
        return None
    v = transforms(d, fs)
    mu = v.mean(0)
    sd = v.std(0)
    x = (transforms(e, fs) - mu) / sd
    a = ages(c)
    dist = (a - c) / 5
    w = base(e, p)
    m0 = w @ x
    target = np.stack(
        [np.polyval(np.polyfit(d.age, y, 1), a) for y in ((v - mu) / sd).T], axis=1
    )
    target = np.clip(target, x.min(0), x.max(0))
    for j, f in enumerate(fs):
        if f["direction"] == "up":
            target[:, j] = np.maximum(target[:, j], m0[:, j])
        if f["direction"] == "down":
            target[:, j] = np.minimum(target[:, j], m0[:, j])

    def loss(b):
        q = softmax(np.log(w) + dist[:, None] * (x @ b)[None, :], axis=1)
        m = q @ x
        diff = m - target
        grad = (
            2
            * np.mean(
                dist[:, None]
                * (((q * (diff @ x.T)) @ x) - m * (diff * m).sum(1)[:, None]),
                axis=0,
            )
            + 2 * pen * b
        )
        return np.mean((diff**2).sum(1)) + pen * (b @ b), grad

    opt = minimize(
        loss, np.zeros(len(fs)), jac=True, method="L-BFGS-B", bounds=[(-3, 3)] * len(fs)
    )
    assert opt.success or np.linalg.norm(opt.jac) < 1e-4, opt
    return dict(
        mu=mu.tolist(),
        sd=sd.tolist(),
        beta=opt.x.tolist(),
        target=target.tolist(),
        baseline=m0.tolist(),
        features=fs,
    )


def predict(d, c, pool, method, model):
    a = ages(c)
    pr, p = proj(d, c)
    h = pool[H].to_numpy()
    if method == "B0":
        return np.ones((len(a), len(pool))) / len(pool)
    if method == "B1":
        slope = (d.loc[d.age > c - 5, H].mean() - d.loc[d.age <= c - 5, H].mean()) / 5
        return np.array([mean_weights(h, j - c + 60, slope) for j in a])
    w = base(pool, p)
    if model is None:
        return w
    x = (transforms(pool, model["features"]) - model["mu"]) / model["sd"]
    return softmax(
        np.log(w) + ((a - c) / 5)[:, None] * (x @ model["beta"])[None, :], axis=1
    )


def choose(obs, config, save):
    """Choose penalties by equal-weighted validation error on three pseudo-holdouts."""
    rec = []
    final = {m: None for m in methods}
    for method in ["H2", "S1", "S2"] + (["H1"] if "H1" in methods else []):
        scores = []
        for pen in pens:
            errs = []
            for c in cuts[:-1]:
                d = rows(obs, c)
                assert d.age.max() == c
                fs = config[c][method]
                mod = fit(d, c, fs, pen)
                pool = d[d.age > c - 5]
                w = predict(d, c, pool, method, mod)
                expectation = proj(d, c)[0] @ w @ np.eye(3)[grp(pool)]
                val = obs[obs.age.between(c + 1, c + 5)]
                error = abs(expectation - freq(val)).sum() / 2
                errs.append(error)
                rec.append(
                    dict(
                        method=method,
                        cut=c,
                        penalty=str(pen),
                        mix=error,
                        n=len(val),
                        fit=json.dumps(mod),
                    )
                )
            scores.append(np.mean(errs))
        i = max(j for j, v in enumerate(scores) if v <= min(scores) + 1e-10)
        final[method] = fit(rows(obs, 60), 60, config[60][method], pens[i])
        for row in rec:
            if row["method"] == method:
                row["selected"] = row["penalty"] == str(pens[i])
        print(
            method,
            np.round(scores, 6),
            "penalty",
            pens[i],
            "beta",
            final[method] and final[method]["beta"],
        )
    if save:
        pd.DataFrame(rec).to_csv(L / "validation.csv", index=False)
        (L / "fitted.json").write_text(json.dumps(final, indent=2))
    return final
