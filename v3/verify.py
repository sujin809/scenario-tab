"""Verify frozen discoveries on the untouched confirmation split. Offline."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import pandas as pd
from common import holm, summarize
from interaction import interaction
from measure import association, rule, shape

HERE = Path(__file__).resolve().parent


def check_rule(t, v, r):
    """No extrapolation to unseen keys. Test each one-key deletion for minimality."""
    a = rule(t, t, r)
    b = rule(t, v, r)
    exact = all(
        x["support"] >= 50 and not x["violations"] and not x.get("unseen", 0)
        for x in (a, b)
    )
    out = dict(train=a, valid=b)
    if r["kind"] == "fd":
        exact = exact and a["levels"] < a["support"]
        target, *keys = r["cols"]
        redundant = []
        if exact and len(keys) > 1:
            for k in keys:
                smaller = [target] + [x for x in keys if x != k]
                if not rule(t, t, r | {"cols": smaller})["violations"]:
                    redundant.append(k)
        out.update(removable_keys=redundant)
    out["observed_exact"] = bool(exact)
    return out


def directional(result, adj):
    return bool(adj <= 0.05 and result["train_effect"] * result["valid_effect"] > 0)


def audit(t, v, schema, rows, cache=None):
    """Run separate full-budget Holm families for generic, common, 3-, 4-way and role tests."""
    stats = []
    standardized = []
    if cache is None:
        cache = {}
    for r in rows:
        cols = r["cols"]
        n = len(cols)
        if n not in (2, 3, 4) or len(set(cols)) != n or not set(cols) <= set(schema):
            raise ValueError("Invalid frozen column IDs")
        key = (r["kind"], *cols)
        if key not in cache:
            raw = association(t, v, r) if n <= 3 else {"status": "not_selected"}
            standard = (
                association(t, v, r | {"kind": "raw"})
                if r["kind"] in ("missing", "missing_implies")
                else raw
            )
            four = interaction(t, v, cols) if n == 4 else {}
            high = interaction(t, v, cols) if n == 3 else {}
            dist = shape(t, v, r) if r["kind"] == "shape" else {}
            constraint = check_rule(t, v, r) if r["role"] == "C" else {}
            by_kind = {
                "interaction": high or four,
                "shape": dist,
                "missing": raw,
                "raw": raw,
            }
            role_p = by_kind.get(r["kind"], {}).get("p", 1)
            cache[key] = (
                standard,
                dict(
                    **raw,
                    high=high,
                    four=four,
                    shape_test=dist,
                    constraint=constraint,
                    role_p=role_p,
                ),
            )
        standard, results = cache[key]
        standardized.append(standard)
        stats.append(dict(r, **results))
    stats = summarize(stats)
    common = summarize(standardized)
    h_adjust = holm([r["high"].get("p", 1) for r in stats])
    f_adjust = holm([r["four"].get("p", 1) for r in stats])
    role_adjust = holm([r["role_p"] for r in stats])
    seen = set()
    for i, r in enumerate(stats):
        r["selected"] = len(r["cols"]) <= 3
        r["standard_distinct"] = common[i]["distinct"]
        r["standard_replicated"] = common[i]["replicated"]
        r["standard_key"] = common[i].get("key")
        r["h_adj"] = float(h_adjust[i])
        r["four_adj"] = float(f_adjust[i])
        r["h_confirm"] = directional(r["high"], r["h_adj"])
        r["four_confirm"] = directional(r["four"], r["four_adj"])
        group = tuple(sorted(r["cols"]))
        r["unique_h"] = r["h_confirm"] and group not in seen
        r["unique_four"] = r["four_confirm"] and group not in seen
        if r["h_confirm"] or r["four_confirm"]:
            seen.add(group)
        adj = r["role_adj"] = float(role_adjust[i])
        if r["role"] == "C":
            valid = r["constraint"]["observed_exact"] and not r["constraint"].get(
                "removable_keys"
            )
        elif r["kind"] == "interaction":
            valid = directional(r["high"] or r["four"], adj)
        elif r["kind"] == "shape":
            valid = directional(r["shape_test"], adj)
        else:
            valid = (
                adj <= 0.05
                and r.get("valid_diff", 0) > 0
                and r.get("train_diff", 0) > 0
            )
        r["role_support"] = bool(valid)
        r["column_names"] = [schema[k]["name"] for k in r["cols"]]
    return stats


def flat(r):
    out = {
        k: v
        for k, v in r.items()
        if k not in ("usage", "evidence", "high", "four", "shape_test", "constraint")
    }
    for k in ("cols", "column_names", "parents"):
        out[k] = "|".join(map(str, out.get(k, [])))
    for prefix, label in (("h", "high"), ("four", "four"), ("shape", "shape_test")):
        for k in ("p", "train_effect", "valid_effect", "status"):
            out[prefix + "_" + k] = r[label].get(k)
    for k in ("support", "violations", "unseen"):
        out["rule_" + k] = r["constraint"].get("valid", {}).get(k)
    for k in ("observed_exact", "removable_keys"):
        out["rule_" + k] = r["constraint"].get(k)
    return out


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def main(root):
    from run import load, save

    rows = []
    groups = []
    configs = sorted(root.glob("*/*/*/config.json"))
    if not configs:
        raise ValueError("No discovery records")
    current = None
    cache: dict = {}
    for config in configs:
        path = config.parent
        meta = read(config)
        name, seed = meta["dataset"], meta["seed"]
        if current != (name, seed):
            t, v, schema, digest = load(name, seed)
            current = (name, seed)
            cache.clear()
        if meta["digest"] != digest or schema != meta["schema"]:
            raise ValueError("Input changed")
        frozen = read(path / "frozen.json")
        review = read(path / "review.json")
        batch = frozen["rows"]
        if [r["step"] for r in batch] != list(range(meta["budget"])):
            raise ValueError("Incomplete budget")
        for i, r in enumerate(batch):
            r["review"] = review["answer"][f"p{i}"]
        scored = audit(t, v, schema, batch, cache)
        save(path / "checks.json", scored)
        cost = sum(r["usage"]["cost"] for r in scored) + review["usage"]["cost"]
        group = dict(arm=meta["arm"], dataset=name, seed=seed)
        rows.extend([dict(flat(r), **group) for r in scored])
        pairs = set(p for r in scored for p in combinations(sorted(r["cols"]), 2))
        groups.append(
            dict(
                **group,
                pairs=len(pairs),
                calls=len(scored),
                cost=cost,
                waiting=len(frozen.get("pending", [])),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(root / "checks.csv", index=False, encoding="utf-8-sig")
    keys = ["arm", "dataset", "seed"]
    metrics = [
        "executable",
        "replicated",
        "distinct",
        "selected",
        "standard_replicated",
        "standard_distinct",
        "unique_h",
        "unique_four",
        "role_support",
    ]
    summary = pd.DataFrame(groups).merge(
        df.groupby(keys)[metrics].sum(min_count=1).reset_index(),
        on=keys,
        validate="one_to_one",
    )
    summary.to_csv(root / "groups.csv", index=False)
    print(
        summary.groupby("arm")[["calls", "cost", "pairs", *metrics]]
        .sum(min_count=1)
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "runs/main")
    main(p.parse_args().out)
