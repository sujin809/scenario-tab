"""One evaluation-only joint fit per dataset, independent of group membership."""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from umap import UMAP
from fixed_map import legacy
from tables import raw

WORK = Path(os.environ['COH'])
MASKS = Path(os.environ['NEW'])
NAMES = ('Credit', 'Adult', 'Shoppers')
BLOCKS = ('two.pkl', 'more2.pkl', 'more3.pkl')
TARGET = 90000
SEED = 1215
PARAMS = dict(metric='manhattan', min_dist=.12, n_neighbors=30, random_state=SEED,
              n_epochs=120, init='pca', n_jobs=1, compatibility_layout=True)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def inputs(n):
    real = raw(n)
    parts = [real]
    for g in range(5):
        path = WORK / f'{n}_{g}'
        assert (path/'increase.done').exists()
        rows = [pd.read_pickle(path/file) for file in BLOCKS]
        assert [len(x) for x in rows] == [30000]*3
        parts.extend(rows)
    x = legacy.encode(legacy.VIEWS[n][-1], parts, n)
    assert len(x) == len(real) + 5*TARGET and np.isfinite(x).all()
    return x, len(real)


def fit(n):
    assert n in NAMES
    file = WORK / f'{n}_pooled.npz'
    x, count = inputs(n)
    key = digest(x)
    if file.exists():
        with np.load(file) as cache:
            assert cache['key'].item() == key and cache['params'].item() == repr(PARAMS)
            assert cache['real'].shape == (count, 2) and cache['draws'].shape == (5,TARGET,2)
        return
    # Repeated vectors must not create different points or artificial islands.
    # Each is restored to its original position and counted with its own multiplicity.
    binary = np.ascontiguousarray(x).view(np.dtype((np.void, x.dtype.itemsize*x.shape[1]))).ravel()
    _, ix, reverse = np.unique(binary, return_index=True, return_inverse=True)
    order = np.random.default_rng(SEED).permutation(len(ix))
    print('Start', n, x.shape, len(ix), flush=True)
    points = UMAP(verbose=True, **PARAMS).fit_transform(x[ix[order]])[np.argsort(order)]
    if np.ptp(points[:, 0]) < np.ptp(points[:, 1]):
        points = points[:, ::-1]
    coords = points[reverse]
    assert coords.shape == (len(x), 2) and np.isfinite(coords).all()
    temp = file.with_suffix('.tmp.npz')
    np.savez(temp, real=coords[:count], draws=coords[count:].reshape(5, TARGET, 2),
             key=key, params=repr(PARAMS), distinct=len(ix))
    temp.replace(file)
    print('Done', n, count, len(ix), flush=True)


if __name__ == '__main__':
    for name in sys.argv[1:] or NAMES:
        fit(name)
