"""Stage b, code side: parse cards, Gate 1 (format, support, type), dedupe, partition.

Type is decided by code from the table, not by the LLM's label:
  type 1: every condition inside observed support and n(s) >= m
  type 2: every single condition has n >= m but the joint n(s) < m
  type 3: some numeric interval leaves the observed [min, max] (inside domain bounds)
"""

import json
import re

import numpy as np
import pandas as pd


def parse(answer):
    s = answer.strip()
    s = re.sub(r"^```(json)?|```$", "", s, flags=re.M).strip()
    obj = json.loads(s)
    return obj.get("scenarios", obj if isinstance(obj, list) else [])


def cond_mask(d, col, c):
    if "in" in c:
        return d[col].astype(str).isin([str(v) for v in c["in"]]).to_numpy()
    lo, hi = c["range"]
    v = d[col].to_numpy(float)
    return (v >= float(lo)) & (v <= float(hi))


def match(d, conditions):
    m = np.ones(len(d), bool)
    for col, c in conditions.items():
        m &= cond_mask(d, col, c)
    return m


def check(s, d, types, meta, m_min):
    """Return (status, reason, scenario_type, n)."""
    conds = s.get("conditions") or {}
    if not conds or len(conds) > 3:
        return "reject", "needs 1-3 conditions", None, 0
    out_of_range = False
    singles = []
    for col, c in conds.items():
        if col not in d.columns:
            return "reject", f"unknown column {col}", None, 0
        if "in" in c:
            if types[col] != "cat":
                return "reject", f"category set on numeric {col}", None, 0
            vals = set(d[col].astype(str))
            bad = [v for v in c["in"] if str(v) not in vals]
            if bad:
                return "reject", f"unknown categories {bad} in {col}", None, 0
        elif "range" in c:
            if types[col] != "num":
                return "reject", f"range on categorical {col}", None, 0
            lo, hi = map(float, c["range"])
            if lo > hi:
                return "reject", "empty interval", None, 0
            dlo, dhi = meta["columns"].get(col, {}).get("domain") or [None, None]
            if (dlo is not None and lo < dlo) or (dhi is not None and hi > dhi):
                return "reject", f"{col} outside domain bounds", None, 0
            if lo < d[col].min() or hi > d[col].max():
                out_of_range = True
        else:
            return "reject", f"bad condition on {col}", None, 0
        singles.append(int(cond_mask(d, col, c).sum()))
    n = int(match(d, conds).sum())
    if out_of_range:
        t = 3
    elif n >= m_min:
        t = 1
    elif min(singles) >= m_min:
        t = 2
    else:
        return "reject", f"single condition support {min(singles)} < {m_min}", None, n
    return "pass", "", t, n


def gate1(responses, d, types, meta, want_type, m_min=100, dup_jaccard=0.8):
    rows, accepted, masks = [], [], []
    for r in responses:
        try:
            cards = parse(r["answer"])
        except Exception as e:  # malformed JSON counts as a rejected response
            rows.append(
                dict(
                    response=r["response"],
                    id=None,
                    status="reject",
                    reason=f"parse: {e}",
                )
            )
            continue
        for s in cards:
            status, reason, t, n = check(s, d, types, meta, m_min)
            if status == "pass" and t != want_type:
                status, reason = "reject", f"is type {t}, asked type {want_type}"
            if status == "pass":
                m = match(d, s["conditions"])
                for j, mm in enumerate(masks):
                    jac = (m & mm).sum() / max((m | mm).sum(), 1)
                    if jac >= dup_jaccard:
                        status, reason = (
                            "duplicate",
                            f"jaccard {jac:.2f} with {accepted[j]['uid']}",
                        )
                        break
            uid = f"r{r['response']}_{s.get('id')}"
            rows.append(
                dict(
                    response=r["response"],
                    id=s.get("id"),
                    uid=uid,
                    name=s.get("name"),
                    type=t,
                    n=n,
                    share=n / len(d),
                    expected_share=s.get("expected_share"),
                    status=status,
                    reason=reason,
                    conditions=json.dumps(s.get("conditions"), ensure_ascii=False),
                    description=s.get("description"),
                )
            )
            if status == "pass":
                accepted.append(dict(s, uid=uid, n=n, type=t))
                masks.append(m)
    return accepted, pd.DataFrame(rows)


def partition(d, scenarios, m_min=100):
    """Disjoint assignment: most specific (smallest support) first, rest -> residual s0.
    Scenarios left with < m_min rows after assignment are merged into s0."""
    order = sorted(scenarios, key=lambda s: s["n"])
    label = np.full(len(d), "s0", dtype=object)
    free = np.ones(len(d), bool)
    kept = []
    for s in order:
        m = match(d, s["conditions"]) & free
        if m.sum() < m_min:
            continue
        label[m] = s["uid"]
        free &= ~m
        kept.append(s)
    return label, kept
