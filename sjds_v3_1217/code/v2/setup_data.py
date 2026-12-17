from pathlib import Path
import numpy as np, pandas as pd, json
from sjds.common import load, column_types, Discretizer, violations

seeds = range(1214, 1219)


def setup(name):
    meta, raw, test = load(name)
    out = Path("v2/out") / name
    (out / "tables").mkdir(parents=True, exist_ok=True)
    # Construct a benchmark split before synthesis. Prefer dense ordinal grids with few ties.
    scores = {}
    for c, k in column_types(raw).items():
        if k != "num":
            continue
        x = raw[c]
        v = np.sort(x.unique())
        step = np.median(np.diff(v))
        cut = x.quantile(0.9, interpolation="lower")
        if (x > cut).mean() < 0.04 or len(v) < 24:
            continue
        scores[c] = min(1, step * (len(v) - 1) / np.ptp(v)) * (
            1 - x.value_counts(normalize=True).max()
        )
    axis = max(scores, key=scores.get)
    cut = int(raw[axis].quantile(0.9, interpolation="lower"))
    tr = raw[raw[axis] <= cut].reset_index(drop=True)
    grid = np.sort(tr[axis].unique())
    high = int(cut + 8 * np.median(np.diff(grid)))
    te = test[test[axis] <= cut].reset_index(drop=True)
    hidden = test[test[axis].between(cut, high, inclusive="right")].reset_index(
        drop=True
    )
    return meta, tr, te, hidden, axis, high, out


if __name__ == "__main__":
    for name in ["adult", "default"]:
        m, t, e, h, c, b, o = setup(name)
        print(name, len(t), len(e), len(h), c, t[c].max(), b, t.dtypes.value_counts())
