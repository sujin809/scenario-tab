"""Stage e: standard tabular-synthesis fidelity / utility / privacy, plus per-scenario fidelity."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder

from .common import violations


def tvd(a, b):
    p = a.value_counts(normalize=True)
    q = b.value_counts(normalize=True)
    return 0.5 * p.subtract(q, fill_value=0).abs().sum()


def pair_tvd(za, zb, cols):
    out = []
    for a, b in combinations(cols, 2):
        out.append(tvd(za[a] + "|" + za[b], zb[a] + "|" + zb[b]))
    return float(np.mean(out))


def c2st(za, zb, seed=1215):
    enc = OneHotEncoder(handle_unknown="ignore")
    X = enc.fit_transform(pd.concat([za, zb]))
    y = np.r_[np.zeros(len(za)), np.ones(len(zb))]
    m = ExtraTreesClassifier(
        n_estimators=32,
        min_samples_leaf=10,
        n_jobs=2,
        random_state=seed,
        class_weight="balanced",
    )
    p = cross_val_predict(
        m,
        X,
        y,
        cv=StratifiedKFold(3, shuffle=True, random_state=seed),
        method="predict_proba",
    )[:, 1]
    return roc_auc_score(y, p)


def tstr(z_syn, z_te, target, positive):
    enc = OneHotEncoder(handle_unknown="ignore")
    Xs = enc.fit_transform(z_syn.drop(columns=target))
    ys = (z_syn[target] == positive).astype(int)
    m = LogisticRegression(max_iter=600, solver="liblinear", random_state=0).fit(Xs, ys)
    p = m.predict_proba(enc.transform(z_te.drop(columns=target)))[:, 1]
    yt = (z_te[target] == positive).astype(int)
    return roc_auc_score(yt, p), f1_score(yt, p >= 0.5)


def exact_copy_rate(syn, tr):
    key = lambda d: pd.util.hash_pandas_object(d.astype(str), index=False)
    return float(np.isin(key(syn).to_numpy(), key(tr).to_numpy()).mean())


def evaluate(syn, tr, te, disc, meta, assign=None):
    cols = list(tr.columns)
    syn = syn[cols]
    zs, zt = disc(syn), disc(te)
    target = meta["target"]
    positive = meta["columns"][target]["categories"][1]
    auc, f1 = tstr(zs, zt, target, positive)
    r = dict(
        col_tvd=float(np.mean([tvd(zs[c], zt[c]) for c in cols])),
        pair_tvd=pair_tvd(zs, zt, cols),
        c2st_auc=c2st(zt, zs),
        tstr_auc=auc,
        tstr_f1=f1,
        exact_copy=exact_copy_rate(syn, tr),
        rule_violation=float(violations(syn, meta.get("rules", [])).mean()),
    )
    if assign is not None:
        ls, lt = assign(syn), assign(te)
        ids = pd.Series(lt).value_counts(normalize=True)
        ps = pd.Series(ls).value_counts(normalize=True).reindex(ids.index, fill_value=0)
        r["scenario_share_tvd"] = 0.5 * float((ps - ids).abs().sum())
        inner = []
        for u, w in ids.items():
            a, b = zs[ls == u], zt[lt == u]
            if len(a) >= 20 and len(b) >= 20:
                inner.append((w, pair_tvd(a, b, cols)))
        r["within_scenario_pair_tvd"] = float(
            sum(w * v for w, v in inner) / sum(w for w, _ in inner)
        )
    return r
