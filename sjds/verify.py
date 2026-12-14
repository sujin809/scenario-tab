"""Verify replayed aggregate results against the checked-in experiment."""

import pandas as pd

from .paths import OUT, ROOT


def main():
    for reference in sorted((ROOT / "results").glob("*/*.csv")):
        rel = reference.relative_to(ROOT / "results")
        if rel.name == "hashes.csv":
            continue
        actual = OUT / rel
        pd.testing.assert_frame_equal(
            pd.read_csv(reference),
            pd.read_csv(actual),
            check_dtype=False,
            rtol=1e-8,
            atol=1e-10,
        )
        print("OK", rel)


if __name__ == "__main__":
    main()
