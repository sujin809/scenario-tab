"""Train-only low-order summaries. Cells never include labels or row values."""
from itertools import combinations

import numpy as np
import pandas as pd

from common import _codes, _numeric


def _entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum())


def _marginal(codes):
    counts = np.bincount(codes)
    return codes, len(counts), _entropy(counts)


def _joint(x, y):
    # Keep memory linear in rows even for two continuous raw columns.
    ids = x[0].astype(np.int64, copy=False) * y[1] + y[0]
    if x[1] * y[1] <= len(ids):
        hist = np.bincount(ids)
        cells = np.flatnonzero(hist)
        return cells, hist[cells]
    return np.unique(ids, return_counts=True)


def _fraction(numerator, denominator):
    return float(np.clip(numerator / denominator, 0, 1)) if denominator else 0.0


def _nmi(x, y):
    total = x[2] + y[2]
    if not x[2] or not y[2]:
        return 0.0
    _, counts = _joint(x, y)
    return _fraction(2 * (total - _entropy(counts)), total)


def build(t):
    """Return map[target][key]. Missingness is one category except in numeric order.

    fd is empirical I(target;key)/H(target), set to zero for trivial unique
    keys or constant targets. repeat is the mass on non-singleton key values.
    Use fd * repeat when comparing differently sized key vocabularies.
    """
    if t.empty or not t.columns.is_unique:
        raise ValueError("Expected a nonempty table with unique column names")
    raw, binned, missing, numeric, repeat = {}, {}, {}, {}, {}
    for c in t:
        s = t[c]
        ids = pd.factorize(s, use_na_sentinel=False)[0]
        raw[c] = _marginal(ids)
        binned[c] = _marginal(_codes(s, s))
        missing[c] = _marginal(s.isna().to_numpy(dtype=np.int64))
        repeat[c] = float((len(t) - (np.bincount(ids) == 1).sum()) / len(t))
        if _numeric(s):
            numeric[c] = s.to_numpy(dtype=float, na_value=np.nan)

    result: dict[str, dict[str, dict]] = {c: {} for c in t}
    for a, b in combinations(t.columns, 2):
        dep = _nmi(binned[a], binned[b])
        missing_dep = _nmi(missing[a], missing[b])
        cells, counts = _joint(raw[a], raw[b])
        info = raw[a][2] + raw[b][2] - _entropy(counts)
        for target, key, key_ids in (
            (a, b, cells % raw[b][1]),
            (b, a, cells // raw[b][1]),
        ):
            modes = np.zeros(raw[key][1], dtype=np.int64)
            np.maximum.at(modes, key_ids, counts)
            le_rate, le_support = 0.0, 0
            if target in numeric and key in numeric:
                x, y = numeric[target], numeric[key]
                le_support = int((~np.isnan(x) & ~np.isnan(y)).sum())
                if le_support:
                    le_rate = float((x <= y).sum() / le_support)
            result[target][key] = dict(
                dep=dep,
                fd=_fraction(info, raw[target][2]) if repeat[key] else 0.0,
                repeat=repeat[key],
                violations=int(len(t) - modes.sum()),
                missing_dep=missing_dep,
                le_rate=le_rate,
                le_support=le_support,
            )
    return result
