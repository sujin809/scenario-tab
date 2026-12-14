"""Reduce per-band and post-hoc outputs to the published aggregates."""

import pandas as pd

from .paths import OUT


def main():
    adult = OUT / "adult"
    b = pd.read_csv(adult / "bands.csv")
    b[b.g == "short"].groupby(["method", "low"])[
        ["band_n", "band_mean", "share"]
    ].mean().rename(columns={"share": "short_share"}).to_csv(adult / "age_profile.csv")
    cols = ["pair", "mix", "trend", "keep"]
    d = pd.read_csv(adult / "draw_diagnostic.csv")
    d.groupby("method")[cols].mean().to_csv(adult / "draw_summary.csv")
    c = OUT / "controlled"
    d = pd.read_csv(c / "C_stress.csv")
    d.groupby(["n", "actual_knot", "case", "method"])[["tvd", "any_fp"]].mean().to_csv(
        c / "stress.csv"
    )


if __name__ == "__main__":
    main()
