"""Local operators for frozen claims. No final test data or synthetic tables."""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from common import evaluate_one, _codes
from interaction import interaction


def rule(train, frame, r):
    a, b, *extra = r["cols"]
    x, y = frame[b], frame[a]
    kind = r["kind"]
    if kind == "fd":
        # Assign one code per joint key, including missingness as a value.
        cols = [b, *extra]
        data = pd.concat([train[cols], frame[cols]], ignore_index=True)
        keys = (
            data.groupby(cols, sort=False, dropna=False, observed=True)
            .ngroup()
            .to_numpy()
        )
        values = pd.factorize(pd.concat([train[a], y]), use_na_sentinel=False)[0]
        n = len(train)
        counts = (
            pd.DataFrame({"k": keys[:n], "v": values[:n]}).value_counts().reset_index()
        )
        mode = counts.drop_duplicates("k").set_index("k").v
        pred = pd.Series(keys[n:]).map(mode)
        supported = pred.notna()
        wrong = supported & pred.ne(values[n:])
        return dict(
            violations=int(wrong.sum()),
            support=int(supported.sum()),
            levels=len(mode),
            unseen=int((~supported).sum()),
        )
    if kind == "le":
        supported = x.notna() & y.notna()
        wrong = supported & (y > x)
    elif kind == "sum":
        z = frame[extra[0]]
        supported = x.notna() & y.notna() & z.notna()
        wrong = supported & y.ne(x + z)
    elif kind == "missing_implies":
        supported = x.isna()
        wrong = supported & y.notna()
    else:
        raise ValueError(kind)
    return dict(violations=int(wrong.sum()), support=int(supported.sum()))


def association(t, v, r):
    a, b, *extra = r["cols"]
    if not extra:
        expr = f"missing({b})" if r["kind"] in ("missing", "missing_implies") else b
        return evaluate_one(t, v, dict(target=a, expr=expr), None)
    n = len(t)
    codes = [
        _codes(t[k], pd.concat([t[k], v[k]], ignore_index=True)) for k in [b, *extra]
    ]
    groups = pd.Series(list(zip(*codes)), dtype=object)
    x = pd.DataFrame({a: t[a], "pair": groups[:n]})
    y = pd.DataFrame({a: v[a], "pair": groups[n:].reset_index(drop=True)})
    result = evaluate_one(x, y, dict(target=a, expr="pair"), None)
    if "variables" in result:
        result["variables"] = len(r["cols"])
    return result


def shape(train, valid, r):
    """Find maximal CDF separation on train, confirm the frozen event on valid."""
    a, b = r["cols"]
    out = dict(status="inconclusive", p=1.0)
    if not pd.api.types.is_numeric_dtype(train[a]) or not train[b].notna().any():
        return out
    numeric = pd.api.types.is_numeric_dtype(train[b])
    cut = train[b].median() if numeric else train[b].mode().iloc[0]
    out.update(
        partner_op="above" if numeric else "equal",
        partner_cut=cut.item() if isinstance(cut, np.generic) else cut,
    )
    for label, df in [("train", train), ("valid", valid)]:
        clean = df[[a, b]].dropna()
        flag = clean[b] > cut if numeric else clean[b] == cut
        x = clean.loc[flag, a].to_numpy()
        y = clean.loc[~flag, a].to_numpy()
        if min(len(x), len(y)) < 50:
            return out
        if label == "train":
            vals = np.unique(np.concatenate([x, y]))
            diff = np.searchsorted(np.sort(x), vals, side="right") / len(
                x
            ) - np.searchsorted(np.sort(y), vals, side="right") / len(y)
            k = int(np.argmax(np.abs(diff)))
            threshold = float(vals[k])
            if diff[k] == 0:
                return out
            side = "greater" if diff[k] > 0 else "less"
            out.update(target_le=threshold, side=side)
        sx, sy = int((x <= threshold).sum()), int((y <= threshold).sum())
        table = [[sx, len(x) - sx], [sy, len(y) - sy]]
        out[label + "_cells"] = table
        out[label + "_effect"] = sx / len(x) - sy / len(y)
    out.update(status="tested", p=float(fisher_exact(table, alternative=side).pvalue))
    return out


def evidence(t, r):
    """Adaptive discovery screens only. Confirmatory statistics are separate."""
    if r["role"] == "C":
        obs = rule(t, t, r)
        supported = obs["support"] >= 50 and obs.get("levels", 0) < obs["support"]
        return dict(
            executed=bool(obs["support"]),
            signal=bool(supported and not obs["violations"]),
            **obs,
        )
    if r["kind"] in ("interaction", "shape"):
        h = shape(t, t, r) if r["kind"] == "shape" else interaction(t, t, r["cols"])
        return dict(
            executed=h["status"] == "tested",
            signal=bool(h["p"] <= 0.05),
            train_contrast=round(h.get("train_effect", 0), 7),
        )
    s = association(t, t, r)
    return dict(
        executed=s["status"] in ("supported", "small_group"),
        train_contrast=round(s.get("train_diff", 0), 5),
        signal=bool(s.get("p", 1) <= 0.05),
    )
