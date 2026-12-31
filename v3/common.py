"""Frozen one-vs-rest association endpoint shared across proposal methods.

Only the expression/target is scored. This endpoint cannot establish an
interaction, a functional dependency, or the truth of the prose rationale.
"""
import ast
from hashlib import sha256
from math import ceil
import operator

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


def _numeric(column):
    return pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(
        column
    )


def _codes(train, values):
    """Numeric resolution grows while the joint grid remains O(sqrt(n))."""
    observed = train.dropna()
    bins = ceil(len(observed) ** 0.25)
    if _numeric(train) and observed.nunique() > bins:
        cuts = observed.quantile(np.arange(1, bins) / bins).unique()
        codes = np.searchsorted(cuts, values.to_numpy(dtype=float, na_value=np.nan))
        codes[values.isna()] = len(cuts) + 1
        return codes
    # Relabel the observed union for counting only, keeping missing as a cell.
    return pd.factorize(values, use_na_sentinel=False)[0]


OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Gt: operator.gt,
    ast.Lt: operator.lt,
    ast.Eq: operator.eq,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
}


def context(expr, train, other):
    """Interpret only array operations. No eval, attributes, indexing or literals."""
    tree = ast.parse(expr, mode="eval")
    if len(list(ast.walk(tree))) > 128:
        raise ValueError("expression resource limit")
    names = set()

    def read(node):
        if isinstance(node, ast.Name) and node.id in train:
            names.add(node.id)
            return train[node.id], other[node.id]
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and len(node.args) == 1
            and not node.keywords
        ):
            a, b = read(node.args[0])
            if node.func.id == "missing":
                return a.isna(), b.isna()
            if node.func.id == "freq":
                freq = a.value_counts(normalize=True)
                return a.map(freq), b.map(freq)
            if pd.api.types.is_numeric_dtype(a):
                if node.func.id == "above":
                    return a > a.median(), b > a.median()
                if node.func.id == "abs":
                    return a.abs(), b.abs()
                if node.func.id == "rank":
                    ref = np.sort(a.dropna())
                    if not len(ref):
                        raise ValueError("empty rank reference")
                    return tuple(
                        pd.Series(
                            np.searchsorted(ref, v, side="right") / len(ref)
                        ).mask(v.isna())
                        for v in (a, b)
                    )
        op: type
        if isinstance(node, ast.BinOp):
            op, left, right = type(node.op), node.left, node.right
        elif isinstance(node, ast.Compare) and len(node.ops) == 1:
            op, left, right = type(node.ops[0]), node.left, node.comparators[0]
        else:
            raise ValueError("unsupported expression")
        if op not in OPS:
            raise ValueError("unsupported operator")
        out = []
        for x, y in zip(read(left), read(right)):
            if op in (ast.BitAnd, ast.BitOr):
                if not all(pd.api.types.is_bool_dtype(v) for v in (x, y)):
                    raise ValueError("expected predicates")
            elif op != ast.Eq:
                x, y = x.astype(float), y.astype(float)
            out.append(OPS[op](x, y))
        return tuple(out)

    with np.errstate(over="raise", invalid="raise"):
        a, b = read(tree.body)
    if any(pd.api.types.is_numeric_dtype(v) and np.isinf(v).any() for v in (a, b)):
        raise ValueError("nonfinite context")
    return a, b, sorted(names)


def holm(p):
    order = np.argsort(p)
    values = np.asarray(p)[order] * np.arange(len(p), 0, -1)
    return np.minimum(1, np.maximum.accumulate(values))[np.argsort(order)]


def contrast(a, b, y, z):
    """Freeze one binary target event and exposure on train, then apply unchanged."""
    n = len(a)
    x = _codes(a, pd.concat([a, b], ignore_index=True))
    t = _codes(y, pd.concat([y, z], ignore_index=True))
    width = int(t[:n].max() + 1)
    size = int((x[:n].max() + 1) * width)
    joint = np.bincount(x[:n] * width + t[:n], minlength=size).reshape(-1, width)
    residual = joint - np.outer(joint.sum(axis=1), joint.sum(axis=0)) / n
    event = np.abs(residual).sum(axis=0).argmax()
    selected = np.flatnonzero(residual[:, event] > 0)
    mask = np.isin(x, selected)
    outcome = t == event
    # Identical train partitions count once, including swapped labels.
    key = sha256(
        np.packbits(np.r_[mask[:n] ^ mask[0], outcome[:n] ^ outcome[0]]).tobytes()
    ).hexdigest()
    return mask, outcome, key


def counts(mask, outcome):
    return np.bincount(mask.astype(int) * 2 + outcome, minlength=4).reshape(2, 2)


def evaluate_one(train, valid, p, focus):
    name = p.get("target", "")
    expr = p.get("expr", "")
    if name not in train or not expr or len(expr) > 512:
        return {"status": "format"}
    try:
        a, b, names = context(expr, train, valid)
    except (
        ValueError,
        SyntaxError,
        TypeError,
        OverflowError,
        RecursionError,
        FloatingPointError,
    ):
        return {"status": "expression"}
    if focus and (name != focus[0] or focus[1] not in names):
        return {"status": "focus"}
    if name in names or a.nunique(dropna=False) < 2:
        return {"status": "target_or_constant"}
    mask, outcome, key = contrast(a, b, train[name], valid[name])
    row = dict(status="supported", key=name + key, variables=len(names) + 1)
    n = len(train)
    for label, part in [("train", slice(None, n)), ("valid", slice(n, None))]:
        table = counts(mask[part], outcome[part])
        row[label + "_cells"] = table.tolist()
        if table.sum(axis=1).min() < 50:
            row["status"] = "small_group"
            return row
        rates = table[:, 1] / table.sum(axis=1)
        row[label + "_diff"] = float(rates[1] - rates[0])
    row["p"] = float(fisher_exact(table, alternative="greater").pvalue)
    return row


def summarize(rows):
    """Score one ordered dataset/seed/arm family. Every attempt uses a slot."""
    adjusted = holm([row.get("p", 1.0) for row in rows])
    results = []
    seen = set()
    for row, adj in zip(rows, adjusted):
        replicated = bool(
            adj <= 0.05 and row.get("valid_diff", 0) > 0 and row.get("train_diff", 0) > 0
        )
        key = row.get("key")
        results.append(
            dict(
                row,
                executable=row["status"] in ("supported", "small_group"),
                adjusted=float(adj),
                replicated=replicated,
                distinct=replicated and key not in seen,
            )
        )
        # Keep first occurrence semantics from the original groupby/duplicated.
        seen.add(key)
    return results
