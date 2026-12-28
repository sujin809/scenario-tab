"""Check coverage on the same hidden groups and same generated rows, outside UMAP."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

from tables import TARGET, Space, observed, raw

HERE = Path(__file__).resolve().parent
LOW = Path(os.environ["LOW"])
SRC = Path(os.environ["SRC"])
PREVIOUS = HERE.parent / "2026-12-27-low-density/results/coverage.csv"
SIZES = {"Credit": (15, 20), "Adult": (6, 12), "Shoppers": (7, 16)}
ARMS = ("base", "extra", "sparse")


def features(name, table, expanded):
    # Keep all original dimensions and transforms. Add remaining context
    # recorded by the cutoff and present in both real and synthetic schemas.
    core = observed(name, table)
    if not expanded:
        return core
    if name == "Credit":
        # Do not introduce September information or count each monthly amount twice.
        context = table[["AGE", "LIMIT_BAL", "SEX", "MARRIAGE", "EDUCATION"]]
    else:
        context = table.drop(columns=[*core.columns, TARGET[name]])
        if name == "Shoppers" and "PageValues" in context:
            context = context.drop(columns="PageValues")
    return pd.concat([core, context], axis=1, verify_integrity=True)


def measure(name, real, hidden, frames, expanded):
    # Match 2026-12-27-relations/evaluate.py::geometry and the fixed coverage rule.
    view = features(name, real, expanded)
    assert view.shape[1] == SIZES[name][expanded]
    encoder = Space(view)
    x = encoder.encode(view).astype(float)
    h = x[hidden]
    radius = cKDTree(h).query(h, k=[6])[0].ravel()
    synth = []
    for frame in frames:
        data = features(name, frame, expanded)
        assert len(data) == 10000 and list(data) == list(view)
        synth.append(encoder.encode(data))
    query, ix = np.unique(np.vstack(synth).astype(float), axis=0, return_inverse=True)
    if name == "Adult":
        # Maintain the original tie handling for discrete profiles.
        model = NearestNeighbors(n_neighbors=15, algorithm="brute", n_jobs=1).fit(x)
        neighbors = model.kneighbors(query, return_distance=False)
    else:
        neighbors = cKDTree(x).query(query, k=15)[1]
    accepted = (hidden[neighbors].sum(axis=1) >= 8)[ix]
    covered = {}
    for key, xy, ok in zip(ARMS, synth, np.split(accepted, len(ARMS)), strict=True):
        distance = cKDTree(xy[ok]).query(h)[0]
        covered[key] = distance <= radius + 1e-8
    return covered


def audit(name):
    source = pd.read_csv(PREVIOUS)
    records = source[source.dataset == name].set_index("arm")
    g = records.loc["sparse", "fold"]
    assert records.fold.nunique() == 1
    real = raw(name)
    hidden = np.load(SRC / name / "labels1227.npy") == g
    assert hidden.sum() == records.loc["sparse", "held"]
    for key, mask in (("train", ~hidden), ("hidden", hidden)):
        pd.testing.assert_frame_equal(real.loc[mask].reset_index(drop=True),
                                      pd.read_pickle(SRC / name / f"{key}{g}.pkl"), check_exact=True)
    frames = [pd.read_pickle(LOW / name / f"{key}.pkl") for key in ARMS]
    result = []
    for expanded in (False, True):
        covered = measure(name, real, hidden, frames, expanded)
        base = covered["base"]
        for key in ("extra", "sparse"):
            hits = base | covered[key]
            if not expanded:
                assert int(base.sum()) == records.loc[key, "base_hits"]
                assert int(hits.sum()) == records.loc[key, "total_hits"]
                assert int(covered[key].sum()) == records.loc[key, "added_hits"]
            result.append(dict(dataset=name, features="expanded" if expanded else "clustering",
                               dimensions=SIZES[name][expanded], held=int(hidden.sum()),
                               added="Type 1" if key == "extra" else "Type 2",
                               base_hits=int(base.sum()), additional_hits=int((hits & ~base).sum()),
                               covered=int(hits.sum()), coverage=float(hits.mean())))
    return result


if __name__ == "__main__":
    # Individual cached aggregate fragments allow independent replays.
    cache = Path(os.environ["CACHE"]).resolve()
    assert not cache.is_relative_to(HERE.parents[2])
    for name in sys.argv[1:] or SIZES:
        assert name in SIZES
        table = pd.DataFrame(audit(name))
        table.to_csv(cache / f"{name}_coverage.csv", index=False)
        print(table.to_string(index=False), flush=True)
    if not sys.argv[1:]:
        pd.concat([pd.read_csv(cache / f"{name}_coverage.csv") for name in SIZES],
                  ignore_index=True).to_csv(HERE / "coverage.csv", index=False)
