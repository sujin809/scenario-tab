"""C. Known-base exponential tilts. No test samples used during estimation."""

import itertools

import numpy as np
import pandas as pd

from .paths import output

R = output("controlled")
S, N = 30, 1200
labels = ["mean", "spread", "mix", "bend", "strength", "edge"]
grid = np.array(list(itertools.product([-2, -1, 0, 1, 2], [-1, 1], [-1, 1], [-1, 1])))
y, m, x, z = grid.T
base = -0.47 * y * y + 0.50 * y * m + 0.25 * y * x - 0.28 * m
F = np.stack([y, y * y - 1, m, y, x * y, z * y], axis=-1)
# global sign convention; bend is a second temporal basis for y
betas = np.diag([-0.55, 0.32, 0.72, -0.88, -0.49, 0.55])
B = np.vstack([np.zeros(6), betas, [-0.27, 0.14, 0.40, -0.49, -0.23, 0.31]])
J = np.repeat(np.arange(8), S)
true = B[J]
seeds = np.tile(np.arange(S), 8)
T = np.arange(1, 10)
g = np.repeat((T / 9.0)[:, None], 6, axis=1)
g[:, 3] = np.maximum(T - 3, 0) / 6
A = g[:, :, None] * F.T[None, :, :]


def soft(term):
    v = np.exp(term - term.max(-1, keepdims=True))
    return v / v.sum(-1, keepdims=True)


def prob(b, a):
    return soft(base + np.einsum("bi,tik->btk", b, a))


def info(b, a):
    p = prob(b, a)
    mu = np.einsum("btk,tik->bti", p, a)
    h = np.einsum("btk,tik,tjk->bij", p, a, a, optimize=False) - np.einsum(
        "bti,btj->bij", mu, mu
    )
    return p, h


def fit(freq, a, mask):
    b = np.zeros(mask.shape)
    for j in range(15):
        p, h = info(b, a)
        grad = np.einsum("btk,tik->bi", freq - p, a) * mask
        h = (
            h * mask[:, :, None] * mask[:, None, :]
            + np.eye(6) * 1e-9
            + np.eye(6) * (~mask)[:, None, :]
        )
        step = np.linalg.solve(h, grad[..., None])[..., 0]
        b += step / np.maximum(1, np.max(abs(step), axis=1, keepdims=True) / 0.45)
        if np.max(abs(step)) < 1e-9:
            break
    assert np.max(abs(step)) < 1e-6
    return b


def experiment(mode, n=N, knot=3):
    real = A.copy()
    real[:, 3, :] = np.maximum(T[:, None] - knot, 0) / (9 - knot) * F.T[3]
    shown = real[:6].copy()
    future = real[6:].copy()
    if mode == "hidden":
        shown *= 0
        future = F.T[None, :, :] * np.arange(1, 4)[:, None, None] / 3
        future[:, 3, :] *= np.array([0, 0.75, 1.0])[:, None]
    target = prob(true, future)
    obs = prob(true, shown)
    freq = np.array(
        [
            [
                np.random.default_rng(10000 * seed + j).multinomial(n, p) / n
                for j, p in enumerate(pr)
            ]
            for seed, pr in zip(seeds, obs)
        ]
    )
    if mode == "hidden":
        assert np.all(freq == np.tile(freq[:S], (8, 1, 1)))
    full = np.ones_like(true, dtype=bool)
    linear = full.copy()
    linear[:, 3] = False
    # Methods always see the same candidate trend basis, never the hidden regime start.
    bh = fit(freq, A[:6], full)
    se = np.sqrt(np.diagonal(np.linalg.inv(n * info(bh, A[:6])[1]), axis1=1, axis2=2))
    w = np.abs(bh / se)
    selected = w >= 3
    single = selected & (w == w.max(axis=1, keepdims=True))
    static = np.broadcast_to(F.T, A[:1].shape)
    last = fit(freq[:, -1:], static, linear)
    methods = {
        "base": (0 * true, A[6:]),
        "carry": (last, np.repeat(static, 3, axis=0)),
        "linear": (fit(freq, A[:6], linear), A[6:]),
        "one": (fit(freq, A[:6], single), A[6:]),
        "all": (bh, A[6:]),
        "screen": (fit(freq, A[:6], selected), A[6:]),
        "oracle": (true, future),
    }
    if mode == "visible":
        methods["known_mask"] = (fit(freq, A[:6], true != 0), A[6:])
    out = []
    coeffs = []
    pmfs = []
    for name, (b, a) in methods.items():
        q = prob(b, a)
        assert np.allclose(q.sum(-1), 1) and np.all(q > 0)
        if mode == "hidden" and name != "oracle":
            assert np.allclose(q, np.tile(q[:S], (8, 1, 1)))
        tv = abs(q - target).sum(-1) / 2
        kl = (target * np.log(target / q)).sum(-1)
        inactive = true == 0
        active = ~inactive
        estimated = abs(b) > 1e-7
        comparable = name not in ("carry",) and (mode == "visible" or name == "oracle")
        for i, k in enumerate(J):

            def avg(v):
                return np.mean(v) if len(v) else np.nan

            out.append(
                dict(
                    mode=mode,
                    case="C" + str(k),
                    seed=seeds[i],
                    method=name,
                    tvd=tv[i].mean(),
                    last_tvd=tv[i, -1],
                    kl=kl[i].mean(),
                    lambda_mae=avg(abs(b[i] - true[i])) if comparable else np.nan,
                    active_mae=avg(abs(b[i] - true[i])[active[i]])
                    if comparable
                    else np.nan,
                    false_shift=avg(estimated[i, inactive[i]])
                    if name != "carry"
                    else np.nan,
                    correct_sign=avg((np.sign(b[i]) == np.sign(true[i]))[active[i]])
                    if comparable
                    else np.nan,
                    any_fp=int(any(estimated[i] & inactive[i]))
                    if name != "carry"
                    else np.nan,
                    spurious_z=avg(abs((q[i] - target[i]) @ (y * z)))
                    if not active[i, 5]
                    else np.nan,
                )
            )
            if comparable:
                for term, label in enumerate(labels):
                    coeffs.append(
                        (
                            mode,
                            "C" + str(k),
                            seeds[i],
                            name,
                            label,
                            true[i, term],
                            b[i, term],
                        )
                    )
            if seeds[i] == 0:
                for j in range(3):
                    for row, v, t in zip(grid, q[i, j], target[i, j]):
                        pmfs.append((mode, "C" + str(k), name, j + 7, *row, v, t))
    return out, coeffs, pmfs


def main():
    u, v = experiment("visible"), experiment("hidden")
    d = pd.DataFrame(u[0] + v[0])
    d.to_csv(R / "C_seeds.csv", index=False)
    pd.DataFrame(
        u[1] + v[1],
        columns=["mode", "case", "seed", "method", "coefficient", "truth", "estimate"],
    ).to_csv(R / "C_lambda.csv", index=False)
    pd.DataFrame(
        u[2] + v[2],
        columns=["mode", "case", "method", "time", "Y", "M", "X", "Z", "pred", "truth"],
    ).to_csv(R / "C_pmf_seed0.csv", index=False)
    assert d.query("method=='oracle'").tvd.max() < 1e-12
    s = (
        d.groupby(["mode", "case", "method"])
        .mean(numeric_only=True)
        .drop(columns="seed")
    )
    s["sd_tvd"] = d.groupby(["mode", "case", "method"]).tvd.std()
    s.to_csv(R / "C_summary.csv")
    print(s.tvd.unstack().round(4).to_string())
    print(d.groupby(["mode", "method"]).mean(numeric_only=True).round(5).to_string())

    def test(n, change):
        d = pd.DataFrame(experiment("visible", n=n, knot=change)[0])
        assert d.query("method=='oracle'").tvd.max() == 0
        d["n"] = n
        d["actual_knot"] = change
        return d[["n", "actual_knot", "case", "seed", "method", "tvd", "any_fp"]]

    d = pd.concat([test(150, 3), test(1200, 5)])
    d.to_csv(R / "C_stress.csv", index=False)
    print(d.groupby(["n", "case", "method"]).tvd.mean().unstack().round(4).to_string())
    print(d.groupby(["n", "method"])[["tvd", "any_fp"]].mean().round(5))


if __name__ == "__main__":
    main()
