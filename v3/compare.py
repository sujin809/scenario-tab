"""Offline comparison of complete 30-slot runs. Historical records are frozen."""
from pathlib import Path
import argparse, json, re
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ["arm", "dataset", "seed"]
METRICS = ["standard_distinct", "unique_h", "unique_four", "role_support"]


def tables(root):
    ref = HERE / "reference"
    groups = []
    records = []
    for prior, folder in [(True, ref), (False, root)]:
        group = pd.read_csv(folder / ("history.csv" if prior else "groups.csv"))
        df = pd.read_csv(
            folder / ("history_checks.csv" if prior else "checks.csv"),
            keep_default_na=False,
        )
        assert not df.duplicated(KEY + ["step"]).any()
        assert df.groupby(KEY).size().eq(30).all()
        assert len(group) == (90 if prior else 60)
        for frame in [group, df]:
            frame["arm"] = frame.arm.apply(
                lambda a: a if a.startswith("v1_") else ("v2_" if prior else "v3_") + a
            )
        df["arity"] = df.cols.str.count(r"\|") + 1
        df["triple"] = df.arity.eq(3)
        df["quad"] = df.arity.eq(4)
        df["canonical"] = df.cols.map(lambda x: "|".join(sorted(x.split("|"))))
        df["confirmed_sets"] = df.unique_h & ~df.duplicated(
            ["arm", "dataset", "canonical", "unique_h"]
        )
        df["confirmed_quad_sets"] = False
        if not prior:
            df["confirmed_quad_sets"] = df.unique_four & ~df.duplicated(
                ["arm", "dataset", "canonical", "unique_four"]
            )
            df["ids_match"] = [
                set(re.findall(r"\bx\d+\w*\b", s)) == set(c.split("|"))
                for s, c in zip(df.reason, df.cols)
            ]
            df["review_and_ids"] = df.review.eq("aligned") & df.ids_match
            df["supported_reviewed"] = df.review_and_ids & df.role_support
            df.to_csv(root / "reviewed.csv", index=False, encoding="utf-8-sig")
            df["follow_up"] = df.parents.ne("")
            df["inconclusive"] = df.h_status.eq("inconclusive") | df.four_status.eq(
                "inconclusive"
            )
            df.groupby(["arm", "dataset", "specialist", "arity", "follow_up"]).agg(
                attempts=("step", "size"),
                supported=("role_support", "sum"),
                inconclusive=("inconclusive", "sum"),
                three=("unique_h", "sum"),
                four=("unique_four", "sum"),
                reviewed_support=("supported_reviewed", "sum"),
            ).to_csv(root / "routing.csv", encoding="utf-8-sig")
            # Retain both the mechanical evidence and the reviewer opinion.
            cols = [
                "arm",
                "dataset",
                "seed",
                "step",
                "specialist",
                "kind",
                "column_names",
                "parents",
                "reason",
                "review",
                "ids_match",
                "role_adj",
                "h_adj",
                "four_adj",
                "role_support",
                "unique_h",
                "unique_four",
            ]
            df[df.unique_h | df.unique_four | df.role_support][cols].to_csv(
                root / "findings.csv", index=False, encoding="utf-8-sig"
            )
        groups.append(group)
        records.append(df)
    g = pd.concat(groups, ignore_index=True)
    rows = pd.concat(records, ignore_index=True)
    extras = [
        "triple",
        "quad",
        "confirmed_sets",
        "confirmed_quad_sets",
        "supported_reviewed",
    ]
    extra = rows.groupby(KEY)[extras].sum(min_count=1).reset_index()
    g = g.merge(extra, on=KEY, validate="one_to_one")
    assert len(g) == 150 and g.groupby("arm").size().eq(15).all()
    assert (g.calls == 30).all()
    g.to_csv(root / "all_groups.csv", index=False)
    for key, filename in [(["arm"], "comparison"), (["arm", "dataset"], "by_dataset")]:
        report = g.groupby(key)[
            ["calls", "cost", "pairs", "selected", *METRICS, *extras]
        ].sum(min_count=1)
        report["triple_rate"] = report.unique_h / report.triple
        report["quad_rate"] = report.unique_four / report.quad.replace(0, float("nan"))
        report.to_csv(root / (filename + ".csv"), encoding="utf-8-sig")
        if filename == "comparison":
            print(report.round(4).to_string())
    total = sum(
        json.loads(f.read_text(encoding="utf8"))["usage"]["cost"]
        for f in root.glob("*/inventory.json")
    )
    print(
        "V3 including shared inventory",
        total + g[g.arm.str.startswith("v3_")].cost.sum(),
    )
    return g, rows


def recheck():
    """Check the common three-way endpoint without running old versions."""
    import numpy as np
    from run import load
    from interaction import interaction
    from common import holm

    df = pd.read_csv(HERE / "reference/history_checks.csv").fillna("")
    for (name, seed), rows in df.groupby(["dataset", "seed"]):
        t, v, _, _ = load(name, seed)
        for _, group in rows.groupby("arm"):
            group = group.sort_values("step")
            p = [
                interaction(t, v, r.cols.split("|"))["p"]
                if r.cols.count("|") == 2
                else 1
                for r in group.itertuples()
            ]
            np.testing.assert_allclose(
                holm(p), group.h_adj.to_numpy(), rtol=1e-10, atol=1e-12
            )
    print("Rechecked historical adjusted p:", len(df))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "runs/main")
    p.add_argument("--recheck", action="store_true")
    args = p.parse_args()
    if args.recheck:
        recheck()
    tables(args.out)
