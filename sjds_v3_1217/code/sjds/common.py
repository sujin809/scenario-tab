"""Dataset-agnostic loading, typing, discretization and rule checks.

Nothing here names an Adult column. Dataset specifics live in meta/<name>.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "outputs" / "1215"


def load_meta(name):
    return json.loads((ROOT / "meta" / f"{name}.json").read_text())


def load_table(path, meta):
    fmt = meta.get("format", "csv_noheader")
    if fmt == "csv_noheader":
        d = pd.read_csv(path, header=None, skipinitialspace=True)
        d.columns = meta["raw_columns"]
    elif fmt == "xls":
        d = pd.read_excel(path, engine="calamine", header=meta.get("header_row", 0))
    else:
        d = pd.read_csv(path, skipinitialspace=True)
    d = d.rename(columns=meta.get("rename", {})).drop(columns=meta.get("drop", []))
    for c in meta.get("categorical", []):
        d[c] = d[c].astype(str)
    for c, lab in meta.get("value_labels", {}).items():
        d[c] = d[c].astype(str).map(lambda v: lab.get(v, v))
    return d.reset_index(drop=True)


def load(name):
    meta = load_meta(name)
    d = load_table(ROOT.parent / meta["file"], meta)
    return meta, *split(d, meta.get("n_train", int(round(0.8 * len(d)))))


def split(d, n_train, seed=0):
    """Same permutation rule as the 1214 branch (default_rng(0), first n_train rows)."""
    ids = np.random.default_rng(seed).permutation(len(d))
    return d.iloc[ids[:n_train]].reset_index(drop=True), d.iloc[
        ids[n_train:]
    ].reset_index(drop=True)


def column_types(d, max_levels=15):
    return {
        c: "num"
        if pd.api.types.is_numeric_dtype(d[c])
        and not pd.api.types.is_bool_dtype(d[c])
        and d[c].nunique() > max_levels
        else "cat"
        for c in d.columns
    }


class Discretizer:
    """Quantile bins for numeric columns, fitted on reference data only.

    A point mass (e.g. many zeros) gets its own bin. Values outside the fitted
    range fall into explicit below/above bins, so out-of-range rows stay visible.
    """

    def __init__(self, d, types, bins=8):
        self.types = types
        self.edges = {}
        for c, t in types.items():
            if t != "num":
                continue
            v = d[c].to_numpy(float)
            e = np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)))
            self.edges[c] = e

    def col(self, s):
        c = s.name
        if c not in self.edges:
            return s.astype(str)
        e = self.edges[c]
        v = s.to_numpy(float)
        # bin k covers [e_k, e_{k+1}); last edge inclusive; below/above are -1/len(e)-1
        k = np.searchsorted(e, v, side="right") - 1
        k = np.where(v == e[-1], len(e) - 2, k)
        k = np.where(v > e[-1], len(e) - 1, k)
        return pd.Series(k, index=s.index).astype(str)

    def __call__(self, d):
        return pd.DataFrame({c: self.col(d[c]) for c in d.columns})


def violations(d, rules):
    bad = np.zeros(len(d), bool)
    for r in rules:
        bad |= d.eval(r, engine="python").to_numpy(bool)
    return bad
