"""Stage c (+ d'): the 1214 conditional block sampler, made dataset-agnostic, and baselines.

1214 sample_blocks: pick an anchor row from the reference rows, then redraw column blocks
from donor rows that share progressively coarser keys (min 8 donors per key group).
Here the key columns for each column are its top-k partners by normalized MI on the
reference data (instead of hand-written Adult key lists), and each scenario uses its own
rows as the reference. Scenario condition columns keep the anchor value.
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .common import violations
from .profile import nmi


def key_lists(z, k=4):
    cols = list(z.columns)
    score = {(a, b): nmi(z[a], z[b]) for i, a in enumerate(cols) for b in cols[i + 1 :]}
    out = {}
    for c in cols:
        part = sorted((score.get((c, o), score.get((o, c))), o) for o in cols if o != c)
        out[c] = [o for _, o in reversed(part)][:k]
    return out


def _codes(z):
    return {c: pd.factorize(z[c])[0] for c in z.columns}


def block_sample(src, z, n, rng, keys, fixed=(), min_count=8):
    """src: reference rows (raw values); z: discretized src; fixed: columns not redrawn."""
    src = src.reset_index(drop=True)
    z = z.reset_index(drop=True)
    codes = _codes(z)
    anchor = rng.integers(len(src), size=n)
    cur = {c: codes[c][anchor].copy() for c in z.columns}  # current synthetic codes
    take = {c: anchor.copy() for c in src.columns}  # donor row per column
    for col in src.columns:
        if col in fixed:
            continue
        ks = keys[col]
        ids = np.full(n, -1)
        for depth in range(len(ks), -1, -1):
            kk = ks[:depth]
            if kk:
                src_key = pd.MultiIndex.from_arrays([codes[c] for c in kk])
                syn_key = pd.MultiIndex.from_arrays([cur[c] for c in kk])
                g_src, uniq = pd.factorize(src_key)
                g_syn = uniq.get_indexer(syn_key)
            else:
                g_src = np.zeros(len(src), int)
                g_syn = np.zeros(n, int)
            order = np.argsort(g_src, kind="stable")
            freq = np.bincount(g_src)
            starts = freq.cumsum() - freq
            need = (ids < 0) & (g_syn >= 0)
            okg = np.zeros(n, bool)
            okg[need] = freq[g_syn[need]] >= (min_count if kk else 1)
            sel = need & okg
            g = g_syn[sel]
            ids[sel] = order[starts[g] + rng.integers(freq[g])]
            if (ids >= 0).all():
                break
        take[col] = ids
        cur[col] = codes[col][ids]
    return pd.DataFrame({c: src[c].to_numpy()[take[c]] for c in src.columns})


def with_rules(draw, n, rules, rng, max_rounds=40, keep=None):
    """d': hard-rule mask (+ optional scenario-membership mask) by rejection.
    Returns n valid rows and the rejection rate."""
    got, tried, bad_total = [], 0, 0
    need = n
    for _ in range(max_rounds):
        x = draw(int(need * 1.15) + 10)
        bad = violations(x, rules) if rules else np.zeros(len(x), bool)
        if keep is not None:
            bad |= ~keep(x)
        tried += len(x)
        bad_total += bad.sum()
        got.append(x[~bad])
        need = n - sum(map(len, got))
        if need <= 0:
            break
    out = pd.concat(got).iloc[:n].reset_index(drop=True)
    assert len(out) == n, "rule mask removed too much mass"
    return out, bad_total / tried


def allocate(shares, n):
    raw = np.asarray(shares) / np.sum(shares) * n
    q = np.floor(raw).astype(int)
    q[np.argsort(-(raw - q), kind="stable")[: n - q.sum()]] += 1
    return q


def scenario_mixture(tr, z, label, scenarios, n, rng, keys, rules, assign=None):
    """P_target = sum_s pi_s Q_s; pi_s = observed share (type 1), Q_s = block sampler on s's rows."""
    ids = [s["uid"] for s in scenarios] + ["s0"]
    shares = [(label == u).mean() for u in ids]
    counts = allocate(shares, n)
    fixed_of = {s["uid"]: tuple(s["conditions"]) for s in scenarios}
    fixed_of["s0"] = ()
    parts, rej = [], {}
    for u, k in zip(ids, counts):
        m = label == u
        if k == 0:
            continue
        draw = lambda size, m=m, u=u: block_sample(
            tr[m], z[m], size, rng, keys, fixed_of[u]
        )
        keep = None if assign is None else (lambda x, u=u: assign(x) == u)
        x, rej[u] = with_rules(draw, k, rules, rng, keep=keep)
        x["_scenario"] = u
        parts.append(x)
    out = (
        pd.concat(parts)
        .sample(frac=1, random_state=int(rng.integers(1 << 31)))
        .reset_index(drop=True)
    )
    return out, rej


# ---------- baselines ----------


def independent(tr, n, rng):
    return pd.DataFrame(
        {c: tr[c].to_numpy()[rng.integers(len(tr), size=n)] for c in tr.columns}
    )


def cart(tr, n, rng, first=None, first_values=None, min_leaf=5):
    """Sequential CART synthesis (synthpop style). Optional leading column (e.g. scenario label)."""
    d = tr.copy()
    cols = list(tr.columns)
    if first is not None:
        d.insert(0, first, first_values)
        cols = [first] + cols
    numeric = {
        c for c in cols if pd.api.types.is_numeric_dtype(d[c]) and d[c].nunique() > 15
    }
    enc = {
        c: (d[c].to_numpy(float) if c in numeric else pd.factorize(d[c].astype(str))[0])
        for c in cols
    }
    X = np.column_stack([enc[c] for c in cols]).astype(float)
    syn = np.zeros((n, len(cols)))
    out_idx = {}
    first_rows = rng.integers(len(d), size=n)
    # first column: marginal draw by row index
    out_idx[cols[0]] = first_rows
    syn[:, 0] = X[first_rows, 0]
    for j in range(1, len(cols)):
        Tree = DecisionTreeRegressor if cols[j] in numeric else DecisionTreeClassifier
        t = Tree(min_samples_leaf=min_leaf, random_state=int(rng.integers(1 << 31)))
        t.fit(X[:, :j], X[:, j])
        leaf_tr = t.apply(X[:, :j])
        leaf_syn = t.apply(syn[:, :j])
        order = np.argsort(leaf_tr, kind="stable")
        freq = np.bincount(leaf_tr, minlength=leaf_syn.max() + 1)
        starts = freq.cumsum() - freq
        pick = order[starts[leaf_syn] + rng.integers(freq[leaf_syn])]
        out_idx[cols[j]] = pick
        syn[:, j] = X[pick, j]
    out = pd.DataFrame({c: d[c].to_numpy()[out_idx[c]] for c in cols})
    if first is not None:
        out = out.rename(columns={first: "_scenario"})
    return out


class CARTSynth:
    """Sequential CART fitted once, sampled many times (for rejection in d').

    Column order = [scenario label] + table columns. Numeric columns use regression trees,
    categorical columns classification trees; a synthetic value is copied from a random
    training donor in the same leaf (synthpop style).
    """

    def __init__(self, min_leaf=5, seed=0):
        self.min_leaf, self.seed = min_leaf, seed

    def fit(self, tr, label):
        d = tr.copy()
        d.insert(0, "_s", label)
        self.d = d
        self.cols = list(d.columns)
        self.numeric = {
            c
            for c in self.cols
            if pd.api.types.is_numeric_dtype(d[c]) and d[c].nunique() > 15
        }
        self.codes = {}
        enc = {}
        for c in self.cols:
            if c in self.numeric:
                enc[c] = d[c].to_numpy(float)
            else:
                enc[c], self.codes[c] = pd.factorize(d[c].astype(str))
        self.X = np.column_stack([enc[c] for c in self.cols]).astype(float)
        rng = np.random.default_rng(self.seed)
        self.trees = []
        for j in range(1, len(self.cols)):
            Tree = (
                DecisionTreeRegressor
                if self.cols[j] in self.numeric
                else DecisionTreeClassifier
            )
            t = Tree(
                min_samples_leaf=self.min_leaf, random_state=int(rng.integers(1 << 31))
            ).fit(self.X[:, :j], self.X[:, j])
            leaf = t.apply(self.X[:, :j])
            order = np.argsort(leaf, kind="stable")
            freq = np.bincount(leaf)
            self.trees.append((t, order, freq, freq.cumsum() - freq))
        return self

    def sample(self, label_value, n, rng):
        code = int(np.flatnonzero(self.codes["_s"] == str(label_value))[0])
        syn = np.zeros((n, len(self.cols)))
        syn[:, 0] = code
        idx = {}
        for j, (t, order, freq, starts) in enumerate(self.trees, start=1):
            leaf = t.apply(syn[:, :j])
            f = np.zeros(len(freq) if len(freq) > leaf.max() else leaf.max() + 1, int)
            f[: len(freq)] = freq
            pick = order[starts[leaf] + rng.integers(freq[leaf])]
            idx[self.cols[j]] = pick
            syn[:, j] = self.X[pick, j]
        return pd.DataFrame({c: self.d[c].to_numpy()[idx[c]] for c in self.cols[1:]})


def scenario_mixture_cart(tr, label, scenarios, n, rng, rules, assign, synth=None):
    """SJDS-T1 with c = scenario-conditioned CART: P_target = sum_s pi_s Q_s, d' = rule + membership mask."""
    synth = synth or CARTSynth().fit(tr, label)
    ids = [s["uid"] for s in scenarios] + ["s0"]
    counts = allocate([(label == u).mean() for u in ids], n)
    parts = []
    for u, k in zip(ids, counts):
        if k == 0:
            continue
        x, _ = with_rules(
            lambda size, u=u: synth.sample(u, size, rng),
            k,
            rules,
            rng,
            keep=lambda x, u=u: assign(x) == u,
        )
        parts.append(x)
    return (
        pd.concat(parts)
        .sample(frac=1, random_state=int(rng.integers(1 << 31)))
        .reset_index(drop=True)
    )
