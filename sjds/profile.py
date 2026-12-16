"""Stage a: dataset card. Generic statistics at fixed resolution, no hand-picked variables.

The card is the "background" given to the scenario LLM (SCATTER's C). Every number is
computed by the same code for any table, so the prompt does not encode Adult knowledge.
"""

import math
from itertools import combinations

import numpy as np
import pandas as pd

from .common import Discretizer, column_types


def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def nmi(x, y):
    t = pd.crosstab(x, y).to_numpy(float).copy()
    t = t / t.sum()
    hx, hy = entropy(t.sum(1)), entropy(t.sum(0))
    mi = hx + hy - entropy(t.ravel())
    return mi / math.sqrt(hx * hy) if hx > 0 and hy > 0 else 0.0


def fmt(v):
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def build_card(
    d, meta, top_cats=8, top_pairs=10, cells_per_pair=4, boundary_q=0.1, min_count=30
):
    types = column_types(d)
    disc = Discretizer(d, types)
    z = disc(d)
    n = len(d)
    cols = []
    for c in d.columns:
        m = meta["columns"].get(c, {})
        e = {"name": c, "type": types[c], "description": m.get("description", "")}
        if "unit" in m:
            e["unit"] = m["unit"]
        if types[c] == "num":
            v = d[c].astype(float)
            q = v.quantile([0, 0.05, 0.5, 0.95, 1]).tolist()
            e["observed"] = {
                "min": q[0],
                "p05": q[1],
                "median": q[2],
                "p95": q[3],
                "max": q[4],
            }
            e["domain"] = m.get("domain", [None, None])
            zero = float((v == 0).mean())
            if zero > 0.2:
                e["share_zero"] = round(zero, 3)
        else:
            s = d[c].value_counts(normalize=True)
            e["n_categories"] = int(len(s))
            e["top"] = {k: round(float(p), 3) for k, p in s.head(top_cats).items()}
            if len(s) > top_cats:
                e["other_share"] = round(float(s.iloc[top_cats:].sum()), 3)
        cols.append(e)

    # Dependencies: normalized MI on the same discretization for every pair.
    deps = sorted(
        ((nmi(z[a], z[b]), a, b) for a, b in combinations(d.columns, 2)), reverse=True
    )[:top_pairs]

    # Strongest cells of each dependent pair by |log lift| with enough support.
    cells = []
    for score, a, b in deps:
        t = pd.crosstab(z[a], z[b])
        exp = np.outer(t.sum(1), t.sum(0)) / n
        lift = np.log((t.to_numpy() + 0.5) / (exp + 0.5))
        ok = t.to_numpy() >= min_count
        idx = np.dstack(
            np.unravel_index(np.argsort(-np.abs(lift * ok), axis=None), lift.shape)
        )[0]
        picked = []
        for i, j in idx[:cells_per_pair]:
            if not ok[i, j]:
                continue
            picked.append(
                {
                    a: label(d, disc, a, t.index[i]),
                    b: label(d, disc, b, t.columns[j]),
                    "share": round(t.iat[i, j] / n, 4),
                    "lift": round(float(np.exp(lift[i, j])), 2),
                }
            )
        cells.append({"pair": [a, b], "nmi": round(score, 3), "cells": picked})

    # Boundary profiles of numeric columns: how the top/bottom slice differs from all rows.
    boundary = {}
    for c in d.columns:
        if types[c] != "num" or d[c].quantile(1 - boundary_q) == d[c].quantile(
            boundary_q
        ):
            continue
        out = {}
        for side, mask in (
            ("low", d[c] <= d[c].quantile(boundary_q)),
            ("high", d[c] >= d[c].quantile(1 - boundary_q)),
        ):
            shifts = []
            for o in d.columns:
                if o == c:
                    continue
                if types[o] == "num":
                    sd = d[o].std()
                    eff = (d.loc[mask, o].mean() - d[o].mean()) / sd if sd > 0 else 0
                    shifts.append(
                        (abs(eff), {"column": o, "mean_shift_sd": round(eff, 2)})
                    )
                else:
                    p_all = d[o].value_counts(normalize=True)
                    p_sub = (
                        d.loc[mask, o]
                        .value_counts(normalize=True)
                        .reindex(p_all.index, fill_value=0)
                    )
                    k = (p_sub - p_all).abs().idxmax()
                    shifts.append(
                        (
                            abs(p_sub[k] - p_all[k]) * 3,
                            {
                                "column": o,
                                "category": k,
                                "share_all": round(p_all[k], 3),
                                "share_slice": round(p_sub[k], 3),
                            },
                        )
                    )
            shifts.sort(key=lambda t: -t[0])
            out[side] = {
                "range": [float(d.loc[mask, c].min()), float(d.loc[mask, c].max())],
                "n": int(mask.sum()),
                "top_shifts": [s for _, s in shifts[:4]],
            }
        boundary[c] = out

    return {
        "dataset": {
            "name": meta["name"],
            "description": meta["description"],
            "n_rows": n,
            "target": meta.get("target"),
        },
        "columns": cols,
        "dependencies": cells,
        "boundary_profiles": boundary,
        "rules": meta.get("rules", []),
    }, disc


def label(d, disc, c, code):
    if c not in disc.edges:
        return code
    e = disc.edges[c]
    k = int(code)
    if k < 0:
        return f"<{fmt(float(e[0]))}"
    if k >= len(e) - 1:
        return f">{fmt(float(e[-1]))}"
    hi_inc = "]" if k == len(e) - 2 else ")"
    return f"[{fmt(float(e[k]))}, {fmt(float(e[k + 1]))}{hi_inc}"


def card_text(card, sections=("columns", "dependencies")):
    """Compact plain-text rendering with a fixed layout for every dataset."""
    ds = card["dataset"]
    L = [
        f"DATASET: {ds['name']}. {ds['description']} Rows: {ds['n_rows']}. Target column: {ds['target']}."
    ]
    if "columns" in sections:
        L.append("COLUMNS (observed support in this table):")
        for e in card["columns"]:
            unit = f" [{e['unit']}]" if "unit" in e else ""
            if e["type"] == "num":
                o = e["observed"]
                s = f"- {e['name']} (numeric{unit}): {e['description']}. observed min {fmt(o['min'])}, p05 {fmt(o['p05'])}, median {fmt(o['median'])}, p95 {fmt(o['p95'])}, max {fmt(o['max'])}"
                lo, hi = e.get("domain", [None, None])
                s += f"; domain bounds [{lo if lo is not None else '?'}, {hi if hi is not None else '?'}]"
                if "share_zero" in e:
                    s += f"; share exactly 0 = {e['share_zero']}"
            else:
                tops = ", ".join(f"{k} {v}" for k, v in e["top"].items())
                s = f"- {e['name']} (categorical, {e['n_categories']} levels): {e['description']}. shares: {tops}"
                if "other_share" in e:
                    s += f", others {e['other_share']}"
            L.append(s)
    if "dependencies" in sections:
        L.append(
            "STRONGEST DEPENDENCIES (normalized mutual information) with over/under-represented cells (lift = observed/expected under independence):"
        )
        for p in card["dependencies"]:
            cells = "; ".join(
                f"{p['pair'][0]}={c[p['pair'][0]]} & {p['pair'][1]}={c[p['pair'][1]]}: share {c['share']}, lift {c['lift']}"
                for c in p["cells"]
            )
            L.append(f"- {p['pair'][0]} ~ {p['pair'][1]} (nmi {p['nmi']}): {cells}")
    if "boundary" in sections:
        L.append(
            "BOUNDARY PROFILES of numeric columns (bottom/top 10% slice vs all rows):"
        )
        for c, sides in card["boundary_profiles"].items():
            for side, v in sides.items():
                sh = "; ".join(
                    f"{s['column']} mean {s['mean_shift_sd']:+} sd"
                    if "mean_shift_sd" in s
                    else f"{s['column']}={s['category']} {s['share_all']}->{s['share_slice']}"
                    for s in v["top_shifts"]
                )
                L.append(f"- {c} {side} {v['range']} (n={v['n']}): {sh}")
    if "rules" in sections and card["rules"]:
        L.append("KNOWN DOMAIN RULES (a row violating any is impossible):")
        L += [f"- {r}" for r in card["rules"]]
    return "\n".join(L)
