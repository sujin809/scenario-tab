"""Post-hoc visualization, never used to pick rows or score the generator."""
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from umap import UMAP
from sjds.common import column_types
from tables import observed, Space


def joint(name, real, base, scenario):
    # Same encoder and de-duplication rule as the frozen map.
    encoder = Space(observed(name, base.iloc[:3000]))
    encoded = [encoder.encode(observed(name, df)) for df in (real, base, scenario)]
    unique, inverse = np.unique(np.vstack(encoded), axis=0, return_inverse=True)
    model = UMAP(n_neighbors=30, min_dist=.12, n_jobs=1, n_epochs=180,
                 random_state=1227, transform_seed=1227, compatibility_layout=True)
    return model.fit_transform(unique)[inverse]


def attributes(real, base, scenario):
    # Reference: sjds_v4_1221/code/reference/v4/gpt1221/embed.py.
    # Historical-style display only. Exclude the outcome even in this comparison.
    real, base, scenario = [df.drop(columns="default") for df in (real, base, scenario)]
    assert len(real.columns) == 23 and set(real) == set(base) == set(scenario)
    frame = pd.concat([real, base, scenario], ignore_index=True)
    types = column_types(real)
    types["AGE"] = "num"
    cat = [c for c in real if types[c] == "cat"]
    num = [c for c in real if types[c] == "num"]
    q = real[num].quantile(.05)
    scale = real[num].quantile(.95) - q
    scale = scale.where(scale > 0, real[num].max() - real[num].min()).clip(lower=1)
    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=np.float32)
    enc.fit(real[cat])
    x = np.column_stack([enc.transform(frame[cat]) * .5,
                         ((frame[num] - q) / scale).to_numpy(dtype=np.float32)])
    order = np.random.default_rng(1215).permutation(len(x))
    model = UMAP(n_neighbors=30, min_dist=.12, metric="manhattan", random_state=1215, n_jobs=1)
    xy = model.fit_transform(x[order])[np.argsort(order)]
    return xy[:, ::-1] if np.ptp(xy[:, 0]) < np.ptp(xy[:, 1]) else xy


if __name__ == "__main__":
    name = sys.argv[1]
    historical = name == "Credit_attributes"
    if historical:
        name = "Credit"
    panels = pd.read_csv(Path(__file__).resolve().parent.parent /
                         "2026-12-27-main-umap/results/panels.csv")
    case = panels[panels.main & panels.dataset.eq(name)].iloc[0]
    output = Path(os.environ["CACHE"]).resolve()
    assert not output.is_relative_to(Path(__file__).resolve().parents[3])
    output.mkdir(exist_ok=True, parents=True)
    d = Path(os.environ["LOW"]) / name
    real = pd.read_pickle(Path(os.environ["SRC"]) / name / f"train{case.fold}.pkl")
    base = pd.read_pickle(d / "base.pkl")
    scenario = pd.read_pickle(d / "sparse.pkl")
    assert [len(df) for df in (real, base, scenario)] == [case.train, 10000, 10000]
    if historical:
        xy = attributes(real, base, scenario)
        label = "attributes"
    else:
        xy = joint(name, real, base, scenario)
        label = "history" if name == "Credit" else name
    assert xy.shape == (len(real) + 20000, 2) and np.isfinite(xy).all()
    np.savez_compressed(output / f"{label}.npz", real=xy[:-20000],
                        type1=xy[-20000:-10000], type2=xy[-10000:])
    print(label, "done", flush=True)
