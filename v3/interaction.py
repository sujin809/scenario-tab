"""Exact conditional three- or four-way test on a frozen binary projection.

The null is a log-linear model with all lower terms, no top interaction,
independent rows and no unmodelled structural zeros. Missing rows are excluded
from each tuple; this does not test interactions involving missingness itself.
"""
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp


def _fiber(counts):
    # With fixed (k-1)-margins every one-bit flip reverses the change.
    # Shift the all-ones cell and all cells of equal parity together.
    last = len(counts) - 1
    same = np.array([(i ^ last).bit_count() % 2 == 0 for i in range(len(counts))])
    plus, minus = counts[same], counts[~same]
    shifts = np.arange(-plus.min(), minus.min() + 1)
    bounds = [int(counts[-1] + t) for t in (shifts[0], shifts[-1])]
    # Lower-order sufficient statistics cancel under conditioning. Each table
    # retains multinomial mass proportional to the product of 1 / cell!.
    log_mass = -gammaln(plus + shifts[:, None] + 1).sum(axis=1)
    log_mass -= gammaln(minus - shifts[:, None] + 1).sum(axis=1)
    log_mass -= logsumexp(log_mass)
    effect = -float(shifts @ np.exp(log_mass)) / max(1, int(counts.sum()))
    if np.array_equal(np.sort(plus), np.sort(minus)):
        effect = 0.0  # Exact symmetry around the observed count.
    return bounds, effect, shifts, log_mass


def interaction(train, valid, columns) -> dict[str, Any]:
    """Freeze split rules and tail on train, then test on validation.

    Effect is (all-ones count - conditional null expectation) / complete n.
    Counts are in binary order. The p-value is raw; adjust across proposals.
    """
    cols = list(columns)
    result: dict[str, Any] = dict(
        p=1.0,
        status="inconclusive",
        splits={},
        train_effect=0.0,
        valid_effect=0.0,
        train_bounds=None,
        valid_bounds=None,
    )
    if len(cols) not in (3, 4) or len(set(cols)) != len(cols):
        return result
    for col in cols:
        if col not in train or col not in valid or not train[col].notna().any():
            return result
        series = train[col]
        if pd.api.types.is_numeric_dtype(series):
            rule = {"op": "above", "value": float(series.median())}
        else:
            mode = series.mode().iloc[0]
            if isinstance(mode, np.generic):
                mode = mode.item()
            rule = {"op": "equal", "value": mode}
        result["splits"][col] = rule

    for label, frame in (("train", train), ("valid", valid)):
        complete = frame[cols].dropna()
        index = np.zeros(len(complete), dtype=int)
        for col in cols:
            rule = result["splits"][col]
            cut = rule["value"]
            flag = (
                complete[col] > cut if rule["op"] == "above" else complete[col] == cut
            )
            index = 2 * index + flag.to_numpy(dtype=int)
        counts = np.bincount(index, minlength=1 << len(cols))
        bounds, effect, shifts, log_mass = _fiber(counts)
        result[f"{label}_counts"] = counts.tolist()
        result[f"{label}_bounds"] = bounds
        result[f"{label}_effect"] = effect
    if not result["train_effect"] or len(shifts) == 1:
        return result
    tail = shifts >= 0 if result["train_effect"] > 0 else shifts <= 0
    result["p"] = min(1.0, float(np.exp(logsumexp(log_mass[tail]))))
    result["status"] = "tested"
    return result
