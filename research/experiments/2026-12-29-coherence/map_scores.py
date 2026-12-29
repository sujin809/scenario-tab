"""Checks on the three joint fits. Synthetic data have already been generated."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pooled_map import WORK, MASKS, NAMES, TARGET, PARAMS, inputs, digest

OUT = Path(__file__).resolve().parent/'results'
RATIO = 1.52


def limits(coords):
    # One equal-scale viewport, including every point of all five experiments.
    lo, hi = coords.min(axis=0).astype(float), coords.max(axis=0).astype(float)
    cx, cy = (lo+hi)/2
    r = max((hi[0]-lo[0])/RATIO, hi[1]-lo[1])*.535
    return cx-RATIO*r, cx+RATIO*r, cy-r, cy+r


def check(n):
    split = np.load(MASKS/f'{n}_split.npz')
    labels = split['labels']
    x, count = inputs(n)
    assert len(labels) == count
    with np.load(WORK/f'{n}_pooled.npz') as cache:
        assert cache['key'].item() == digest(x) and cache['params'].item() == repr(PARAMS)
        real, synth = cache['real'], cache['draws']
        distinct = int(cache['distinct'])
    assert real.shape == (len(labels), 2) and synth.shape == (5, TARGET, 2)
    all_xy = np.vstack([real, synth.reshape(-1, 2)])
    assert np.isfinite(all_xy).all()
    a, b, c, d = limits(all_xy)
    real_tree = cKDTree(real)
    ref = pd.read_csv(OUT/'breadth.csv').query('dataset==@n and draws==90000').set_index('fold')
    for g, z in enumerate(synth):
        path = WORK/f'{n}_{g}'
        ix = np.load(path/'indices.npz')
        train, test = ix['train'], ix['test']
        np.testing.assert_array_equal(test, np.flatnonzero(labels == g))
        assert not np.intersect1d(train, test).size
        held = real[test]
        actual = np.load(path/'hits90.npy')
        assert actual.shape == (len(held),) and actual.sum() == ref.at[g, 'covered']
        # Do not transfer Voronoi boundaries to a different projection.
        # Require agreement among the 15 closest real points in this map.
        pos = (labels[real_tree.query(z, k=15)[1]] == g).sum(axis=1) >= 8
        distances = cKDTree(held).query(held, k=[6])[0][:, 0] + 1e-8
        near = cKDTree(z[pos]).query(held)[0] <= distances
        loose = cKDTree(z).query(held)[0] <= distances
        assert np.all(~near | loose)
        np.save(path/'pooled_near.npy', near)
        np.save(path/'pooled_zone.npy', pos)
        yield dict(dataset=n, fold=g, profile=ref.at[g,'profile'], train=len(train),
                   held=len(test), draws=len(z), held_region_draws=pos.sum(),
                   near_without_vote=loose.sum(), near=near.sum(), map_rate=near.mean(),
                   actual=actual.sum(), recovery=actual.mean(), both=(near & actual).sum(),
                   map_only=(near & ~actual).sum(), features_only=(actual & ~near).sum(),
                   neither=(~actual & ~near).sum(), real=len(real), fit_distinct=distinct,
                   total_points=len(all_xy), xmin=a, xmax=b, ymin=c, ymax=d,
                   real_xy_sha256=digest(real))


if __name__ == '__main__':
    table = pd.DataFrame([r for name in NAMES for r in check(name)])
    table.to_csv(OUT/'joint_90000.csv', index=False)
    print(table[['profile', 'held', 'near', 'map_rate', 'actual', 'recovery']].round(4))
