"""Generate all six matched methods from a shared candidate pool."""

import json

import numpy as np
import pandas as pd

from .core import (
    L,
    T,
    ages,
    choose,
    cuts,
    feat,
    freq,
    getf,
    grp,
    human,
    methods,
    predict,
    proj,
    rows,
    split,
)
from .paths import CACHE, output
from .sampling import AGE, SEEDS, T1, H, band_counts, sample_blocks, valid


def prompts(obs, c):
    d = rows(obs, c)
    assert d.age.max() == c

    def summary(b):
        g = grp(b)
        rich = b.income.eq(">50K").to_numpy()
        pro = b.occupation.isin(["Prof-specialty", "Exec-managerial"]).to_numpy()
        return ",".join(
            f"{v:.3f}"
            for v in [
                b[H].mean(),
                *freq(b),
                (b[H] == 40).mean(),
                (b[H] < 20).mean(),
                (b[H] >= 50).mean(),
                rich.mean(),
                pro.mean(),
                (rich & (g == 2)).mean(),
                (pro & (g == 0)).mean(),
            ]
        )

    bands = "\n".join(
        f"{j - 4}-{j} n={len(b)}: " + summary(b)
        for j in [c - 5, c]
        for b in [d[d.age.between(j - 4, j)]]
    )
    pr, p = proj(d, c)
    fore = "\n".join(
        f"{i + c + 1}-{i + c + 5}: "
        + ",".join(
            "%.3f" % a for a in np.average(p[i : i + 5], axis=0, weights=pr[i : i + 5])
        )
        for i in range(0, len(pr), 5)
    )
    return f"""US Adult cross-sectional table. Forecast ages {c + 1} through {ages(c)[-1]} using observed ages through {c} only. No memorized target statistics. Variables include age, weekly hours H, sex, income above 50K (high), occupation (pro=professional or managerial, other=rest), education. Short means H<35, middle 35-40, long H>40.
Observed age bands. Entries: mean H, short, middle, long, exactly 40, below 20, at least 50, high, pro, high AND long, pro AND short. Shares use all rows as denominator.
{bands}
B2 already extrapolates short and long log odds versus middle, preserving within-band joint profiles from the final 5 observed ages. Forecast short,middle,long:
{fore}
Propose up to TWO distinct, ranked, testable additional shifts relative to B2. Choose the variable relationship and statistic yourself. Avoid restating a trend B2 already incorporates. Prefer evidence from the observed bands. Abstain if unsupported. Keep the age counts fixed. We fit coefficients separately. Each term is distance beyond {c} times a standardized statistic. Statistic = measure multiplied by group indicator (joint share or hours contribution over ALL rows). Direction is for the statistic relative to B2, not a coefficient. Allowed measure values: hours,short,middle,long,forty,veryshort (H<20),overtime (H>=50). Allowed group: all,pro,other,high,low,male,female. Use group all for marginal effects. No thresholds on age in this round.
Respond in English as JSON object with key terms (array of objects with measure, group, direction 'up' or 'down', rationale and uncertainty) and preserve (list of relationships to retain). Empty terms allowed. Keep under 350 tokens."""


def call(obs, A):
    from .router import request

    for c in cuts:
        prompt = prompts(obs, c)
        p = A / f"{c}.json"
        if p.exists():
            assert json.loads(p.read_text())["prompt"] == prompt
            continue
        assert len(prompt.encode()) < 2900
        costs = sum(
            json.loads(x.read_text())["usage"]["cost"] for x in A.glob("*.json")
        )
        assert costs + 0.00248 < 0.05
        body = dict(
            model="openai/gpt-4.1-mini",
            temperature=0,
            max_tokens=800,
            provider={"max_price": {"prompt": 0.4, "completion": 1.6}},
            messages=[dict(role="user", content=prompt)],
            response_format={"type": "json_object"},
        )
        res = request("chat/completions", body)
        obj = dict(
            prompt=prompt,
            answer=res["choices"][0]["message"]["content"],
            usage=res["usage"],
            model=res["model"],
            provider=res.get("provider"),
        )
        p.write_text(json.dumps(obj, indent=2))
        print(c, obj["usage"]["cost"], obj["answer"], flush=True)


def configs(o, dry, A):
    cf = {}
    for c in cuts:
        fs = [
            dict(measure="hours", group="pro", direction="down"),
            dict(measure="short", group="all", direction="up"),
        ]
        if not dry:
            obj = json.loads((A / f"{c}.json").read_text())
            assert prompts(o, c) == obj["prompt"]
            ans = json.loads(obj["answer"])
            fs = ans.get("terms", ans.get("key_terms", ans.get("key terms", [])))
            if not isinstance(fs, list):
                raise ValueError("Expected a list of terms")
        f, errors = getf(rows(o, c), fs)
        cf[c] = {"S1": f[:1], "S2": f, "H2": human, "H1": human[:1], "rejected": errors}
    if not dry:
        if len(cf[60]["S2"]) == 1 and "H1" not in methods:
            methods.append("H1")
        (L / "terms.json").write_text(json.dumps(cf, indent=2))
    return cf


def generate(o, dry, A):
    cf = configs(o, dry, A)
    final = choose(o, cf, not dry)
    gates = []
    expected = []
    directions = []
    d = rows(o, 60)
    ref = o[o.relationship.eq("Husband") & o.age.between(37, 50)]
    edge = d[d.age > 55]
    prior, _ = proj(d, 60)
    alloc = band_counts(ages(60), prior, 666)
    assert len(alloc) == 666 and len(np.unique(alloc)) == 15
    print("quotas", np.bincount(alloc)[61:])
    for seed in [1214] if dry else SEEDS:
        rng = np.random.default_rng(seed)
        pools = []
        for name, src, n in [
            ("observed", o, 20000),
            ("type1", ref, 5000),
            ("type2", edge, 24000),
        ]:
            raw = sample_blocks(src, n, rng)
            ok = valid(raw)
            gates.append(
                dict(
                    seed=seed,
                    stage=name,
                    proposed=n,
                    removed=int((~ok).sum()),
                    loss=1 - ok.mean(),
                )
            )
            pools.append(raw[ok].reset_index(drop=True))
        bg, near, pool = pools
        u = rng.random(1500)[:666]
        first = near.iloc[:485].copy()
        first[AGE] = band_counts(np.arange(42, 46), np.ones(4), 485)
        fixed = pd.concat([bg.iloc[:8849], first], ignore_index=True)
        shuffle = np.random.default_rng(seed + 800).permutation(10000)
        basew = predict(d, 60, pool, "B2", None)
        assert np.array_equal(basew, predict(d, 60, pool, "S2", None))
        for method in methods:
            model = final[method]
            w = predict(d, 60, pool, method, model)
            assert np.isfinite(w).all() and (w >= 0).all() and np.allclose(w.sum(1), 1)
            idx = np.zeros(666, int)
            for i, a in enumerate(ages(60)):
                mask = alloc == a
                idx[mask] = np.searchsorted(w[i].cumsum(), u[mask]).clip(
                    max=len(pool) - 1
                )
                p = w[i] @ np.eye(3)[grp(pool)]
                expected.append(
                    dict(
                        seed=seed,
                        method=method,
                        age=a,
                        n=mask.sum(),
                        hours=w[i] @ pool[H].to_numpy(),
                        short=p[0],
                        middle=p[1],
                        long=p[2],
                        ess=1 / np.dot(w[i], w[i]),
                        ess_fraction=1 / np.dot(w[i], w[i]) / len(pool),
                    )
                )
                if method in ["S1", "S2"]:
                    for f in cf[60][method]:
                        x = feat(pool, f)
                        delta = (w[i] - basew[i]) @ x
                        directions.append(
                            dict(
                                method=method,
                                seed=seed,
                                age=a,
                                measure=f["measure"],
                                group=f["group"],
                                sign=f["direction"],
                                delta=delta,
                            )
                        )
            tail = pool.iloc[idx].reset_index(drop=True)
            tail[AGE] = alloc
            tab = (
                pd.concat([fixed, tail], ignore_index=True)
                .iloc[shuffle]
                .reset_index(drop=True)
            )
            assert (
                tab.shape == (10000, 13)
                and not tab.isna().any().any()
                and valid(tab).all()
                and T1(tab).sum() == 485
                and sum(tab.age > 60) == 666
                and tab.age.between(17, 75).all()
            )
            if not dry:
                tab.to_csv(T / f"{method}_{seed}.csv", index=False)
        print("seed", seed, "OK", flush=True)
    if not dry:
        pd.DataFrame(gates).to_csv(L / "gate.csv", index=False)
        pd.DataFrame(expected).to_csv(L / "expectations.csv", index=False)
        pd.DataFrame(directions).to_csv(L / "directions.csv", index=False)


def run(mode):
    o = split()
    if mode == "smoke":
        for c in cuts:
            assert prompts(o, c) == prompts(o[o.age <= c], c)
        generate(o, True, CACHE / "adult")
    elif mode == "live":
        live = output("live")
        call(o, live)
        generate(o, False, live)
    else:
        generate(o, False, CACHE / "adult")
