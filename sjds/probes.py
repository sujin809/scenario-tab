"""Replay the L0–L4 direction prediction experiment using twenty cached responses."""

import hashlib
import json

import numpy as np
import pandas as pd

from .paths import CACHE, DATA, DIGEST, output

R = output("probes")
P = DATA
cases = [(55, 60), (60, 65), (60, 70), (60, 75)]
names = [
    "mean",
    "sd",
    "short",
    "long",
    "high_income",
    "income_gap",
    "occupation_gap",
    "short_accel",
]
tol = np.array([1, 1, 0.04, 0.04, 0.04, 0.06, 2, 0.04])
family = [
    "mean",
    "spread",
    "composition",
    "composition",
    "composition",
    "strength",
    "interaction",
    "threshold",
]
pair = ["age-hours"] * 4 + [
    "age-income",
    "hours-income",
    "occupation-hours",
    "age-hours",
]


def split():
    assert hashlib.sha256(P.read_bytes()).hexdigest() == DIGEST
    a = pd.read_csv(P, header=None, skipinitialspace=True)
    b = pd.DataFrame(
        dict(
            age=a[0],
            h=a[12],
            rich=(a[14] == ">50K").astype(int),
            prof=a[6].isin(["Prof-specialty", "Exec-managerial"]),
        )
    )
    i = np.random.default_rng(0).permutation(len(b))
    return b.iloc[i[:39073]], b.iloc[i[39073:]]


def band(b, k):
    return b[b.age.between(k - 4, k)]


def stat(b):
    h = b.h.to_numpy(float)
    y = b.rich.to_numpy(float)
    p = b.prof.to_numpy(bool)

    def gap(x, m):
        return x[m].mean() - x[~m].mean()

    return np.array(
        [
            h.mean(),
            h.std(),
            (h < 35).mean(),
            (h > 40).mean(),
            y.mean(),
            gap(y, h > 40),
            gap(h, p),
        ]
    )


def fmt(v):
    return ", ".join(f"{x:.3f}" for x in v)


def prompts():
    tr, _ = split()
    for a, t in cases:
        b = tr[tr.age <= a]
        intro = f"""Forecast shifts in the cross-sectional US Adult dataset. Observed ages through {a}. Compare age {t - 4}-{t} to reference {a - 4}-{a}. Do not use memorized Adult statistics. Variables: age, weekly work hours H, income above $50K I, professional/managerial occupation P vs rest. Predict each SIGNED target-minus-reference change, in order:
1 mean H; 2 SD H; 3 share H<35; 4 share H>40; 5 share I; 6 gap in I rates (H>40 minus H<=40); 7 mean H gap (P minus rest); 8 excess short-share change beyond linear projection from reference and the immediately preceding 5-year band (a bend).
Minimum meaningful absolute changes respectively: 1 hour, 1 hour, .04, .04, .04, .06, 2 hours, .04. Use + for meaningful increase, - decrease, 0 for preserve/insufficient evidence. Avoid speculative changes. For H by age choose linear, bend or flat and give approximate age of onset of bend or null. Output ONLY a JSON object with keys signs (array of eight strings, each one of "+","-","0"), shape (string), onset (integer or null), reason (20 words max)."""
        s = stat(b)
        parts = [
            intro,
            "Observed pooled statistics 1-5: "
            + fmt(s[:5])
            + f". Share P {b.prof.mean():.3f}.",
            "Pooled gaps 6-7: "
            + fmt(s[5:])
            + ". Pearson correlations age with H, I, P: "
            + fmt([b.age.corr(b[x]) for x in ["h", "rich", "prof"]]),
            "Observed groups, statistics 1-7 in order:\n"
            + "\n".join(
                f"{j - 4}-{j} n={len(band(b, j))}: " + fmt(stat(band(b, j)))
                for j in [a - 10, a - 5, a]
            ),
            "External qualitative prior: US BLS 2024 reports part-time work is more prevalent among employed ages 65+ than 55-64, and slightly more prevalent at 55-64 than 25-54. Different period and population, not a numerical target.",
        ]
        for k in range(5):
            yield f"{t}_L{k}", "\n".join(parts[: k + 1])


def se2(b):
    h = b.h.to_numpy(float)
    y = b.rich.to_numpy(float)
    p = b.prof.to_numpy(bool)

    def gap(x, m):
        return np.where(
            m, (x - x[m].mean()) / m.mean(), -(x - x[~m].mean()) / (~m).mean()
        )

    v = np.array(
        [
            h,
            (h - h.mean()) ** 2 / (2 * h.std()),
            h < 35,
            h > 40,
            y,
            gap(y, h > 40),
            gap(h, p),
        ]
    )
    return v.var(axis=1, ddof=1) / len(b)


def sign(d, se=0):
    return (
        np.sign(d).astype(int)
        * (np.abs(d) >= tol)
        * (np.abs(d) >= 1.96 * np.asarray(se))
    )


def evaluate(df):
    x = df.pred.to_numpy()
    y = df.truth.to_numpy()
    tp = ((x != 0) & (y != 0)).sum()
    fp = ((x != 0) & (y == 0)).sum()
    d = ((y != 0) & (x == y)).sum()
    n = (y != 0).sum()
    return dict(
        N=len(y),
        changed=n,
        predicted=tp + fp,
        tp=tp,
        fp=fp,
        correct_direction=d,
        precision=tp / (tp + fp) if tp + fp else np.nan,
        recall=tp / n if n else np.nan,
        dir_if_hit=d / tp if tp else np.nan,
        signed_recall=d / n if n else np.nan,
        fsr=fp / (len(y) - n) if len(y) > n else np.nan,
        acc=(x == y).mean(),
    )


def group(d, k):
    return pd.DataFrame(
        [dict(group=j, **evaluate(g)) for j, g in d.groupby(k, sort=False)]
    )


def main():
    tr, te = split()
    rows = []
    calls = []
    for a, t in cases:
        b0, b1, b2, b3 = band(tr, a - 10), band(tr, a - 5), band(tr, a), band(te, t)
        assert b2.index.intersection(b3.index).empty
        v0, v1, v2, v3 = map(stat, (b0, b1, b2, b3))
        u1, u2, u3 = map(se2, (b1, b2, b3))
        r = (t - a) / 5
        d = np.r_[v3 - v2, v3[2] - v2[2] - r * (v2[2] - v1[2])]
        se = np.sqrt(np.r_[u3 + u2, u3[2] + (1 + r) ** 2 * u2[2] + r**2 * u1[2]])
        pred = {
            "preserve": np.zeros(8, int),
            "linear3": sign(np.r_[r * (v2 - v0) / 2, 0]),
            "linear2": sign(np.r_[r * (v2 - v1), 0]),
        }
        for j in range(5):
            m = "L" + str(j)
            o = json.loads((CACHE / "probes" / f"{t}_{m}.json").read_text())
            ans = json.loads(o["answer"])
            assert len(ans["signs"]) == 8
            pred[m] = np.array([{"+": 1, "0": 0, "-": -1}[x] for x in ans["signs"]])
            calls.append(
                dict(
                    end=t,
                    model=m,
                    shape=ans["shape"],
                    onset=ans["onset"],
                    reason=ans["reason"],
                    **{
                        k: o["usage"][k]
                        for k in ["prompt_tokens", "completion_tokens", "cost"]
                    },
                )
            )
        for m, p in pred.items():
            for k, name in enumerate(names):
                rows.append(
                    dict(
                        end=t,
                        ref_end=a,
                        n=len(b3),
                        ref_n=len(b2),
                        model=m,
                        metric=name,
                        pair=pair[k],
                        family=family[k],
                        reference=v2[k] if k < 7 else np.nan,
                        actual=v3[k] if k < 7 else np.nan,
                        delta=d[k],
                        se=se[k],
                        min_effect=tol[k],
                        truth=sign(d, se)[k],
                        effect_only=sign(d)[k],
                        pred=p[k],
                    )
                )
    df = pd.DataFrame(rows)
    c = pd.DataFrame(calls)
    print(c[["prompt_tokens", "completion_tokens", "cost"]].sum())
    c.to_csv(R / "B_calls.csv", index=False)
    df.to_csv(R / "B_detail.csv", index=False)
    for label, subset in [
        ("all", df),
        ("type2", df[df.end > 60]),
        ("effect_only", df.assign(truth=df.effect_only)),
    ]:
        s = group(subset, "model")
        s.to_csv(R / f"B_{label}.csv", index=False)
        print(label, s.round(3).to_string(index=False))
    for k in ["pair", "family"]:
        # binary hit if any probe of this type fires
        z = (
            df.groupby(["end", "model", k])[["truth", "pred"]]
            .agg(lambda x: int((x != 0).any()))
            .reset_index()
        )
        group(z, "model").drop(
            columns=["correct_direction", "dir_if_hit", "signed_recall"]
        ).to_csv(R / f"B_{k}.csv", index=False)
    print(
        df.pivot(
            index=["end", "metric", "truth"], columns="model", values="pred"
        ).to_string()
    )

    out = []
    for a, t in cases:
        v = [band(tr, a - 10), band(tr, a - 5), band(tr, a), band(te, t)]
        means = np.array([stat(b)[0] for b in v])
        var = np.array([se2(b)[0] for b in v])
        r = (t - a) / 5
        w = np.array([r / 2, 0, -1 - r / 2, 1])
        diff = w @ means
        se = (w**2 @ var) ** 0.5
        if abs(diff) >= max(1, 1.96 * se):
            label = "bend"
        elif abs(means[-1] - means[-2]) >= max(1, 1.96 * np.sqrt(var[-1] + var[-2])):
            label = "linear"
        else:
            label = "flat"
        for _, row in c[c.end == t].iterrows():
            out.append(
                dict(
                    end=t,
                    method=row.model,
                    departure=diff,
                    se=se,
                    proxy=label,
                    pred=row["shape"],
                    correct=int(row["shape"] == label),
                )
            )
    s = pd.DataFrame(out)
    s.to_csv(R / "B_shape_exploratory.csv", index=False)
    print(s[s.method == "L4"].to_string(index=False))


if __name__ == "__main__":
    main()
