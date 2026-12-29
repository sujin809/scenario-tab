"""Partition the slide's actual UMAP points. No change to who was held out."""
from pathlib import Path
import os
import hashlib

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
OBS = HERE.parent / '2026-12-28-observed/results'
JOINT = HERE.parent / '2026-12-28-shared-masks/results'
OUTPUT = HERE / 'results'
LOCATIONS = {
    'Credit': ('왼쪽 끝', '왼쪽 가운데', '아래쪽 가운데', '오른쪽 위', '오른쪽 끝'),
    'Adult': ('왼쪽 끝', '왼쪽 위', '아래쪽 가운데', '오른쪽 가운데', '오른쪽 끝'),
    'Shoppers': ('왼쪽 위', '왼쪽 아래', '위쪽 가운데', '아래쪽 가운데', '오른쪽'),
}


def fit(points):
    return KMeans(n_clusters=5, n_init=30, random_state=1227).fit(points)


def assigned(model, points):
    return np.bincount(model.predict(points), minlength=5)


def tables(name):
    work = Path(os.environ['NEXT'])
    path = work / 'shared-masks'
    joint = np.load(path / f'{name}.npz')
    baseline = np.load(work / 'check' / f'{name}_fixed.npz')
    old = baseline['labels']
    np.testing.assert_array_equal(old, joint['labels'])
    held = old == int(joint['rep'])
    real, a, b = (joint[k] for k in ['real', 'base1', 'base2'])
    saved = np.vstack([real[~held], a, b])
    np.testing.assert_array_equal(saved, joint['anchor'])
    checksum = pd.read_csv(JOINT / 'coordinates.csv').set_index('dataset').loc[name].anchor_sha256
    assert hashlib.sha256(saved.tobytes()).hexdigest() == checksum
    info = pd.read_csv(OBS / 'examples.csv').set_index('dataset').loc[name]
    assert info.per_type == len(a) == len(b) == 10000
    assert info.hidden == held.sum() and info.train == (~held).sum()
    hits = np.load(path / f'{name}_hits.npz')
    one, two = hits['type1'], hits['type2']
    assert (one.sum(), two.sum(), (two & ~one).sum()) == (info.type1, info.type2, info.type2_only)
    # Keep the UMAP and axes fixed. Only real points vote for centroids.
    model = fit(real)
    order = np.argsort(model.cluster_centers_[:, 0])
    regions = model.labels_
    rows = []
    ca, cb = assigned(model, a), assigned(model, b)
    for k, label in zip(order, LOCATIONS[name]):
        inside = regions == k
        eligible = inside[held]
        rows.append(dict(dataset=name, region=label, real=inside.sum(),
                         used_in_training=(inside & ~held).sum(), held=eligible.sum(),
                         generated_type1=ca[k], generated_type2=cb[k],
                         reached_by_type1=(eligible & one).sum(), reached_by_type2=(eligible & two).sum(),
                         reached_by_both=(eligible & one & two).sum(),
                         reached_only_by_type2=(eligible & two & ~one).sum()))
    # Use the archived 9k draws in both embeddings, separately from the 10k illustration.
    original = fit(baseline['real'])
    np.testing.assert_array_equal(original.labels_, old)
    assert baseline['synth'].shape == joint['synth'].shape == (5, 2, 9000, 2)
    folds = pd.read_csv(OBS / 'folds.csv').query('dataset == @name').set_index('fold')
    diffs = []
    for g in range(5):
        for mode, layout, classifier in [('original', baseline, original), ('joint', joint, model)]:
            counts = np.array([assigned(classifier, z) for z in layout['synth'][g]])
            assert np.all(counts.sum(axis=1) == 9000)
            delta = np.abs(counts[0] - counts[1]).sum() / 18000
            diffs.append(dict(dataset=name, held_group=folds.loc[g].group, map=mode, per_type=9000,
                              total_variation=delta))
    return rows, diffs, (real, a, b, model, order, held, two & ~one)


if __name__ == '__main__':
    from draw import plot, overview, traits, PdfPages
    OUTPUT.mkdir(exist_ok=True)
    (HERE / 'figures').mkdir(exist_ok=True)
    main, paired, panels = [], [], {}
    with PdfPages(HERE / 'Shared_regions.pdf') as pdf:
        for name in LOCATIONS:
            rows, diffs, data = tables(name)
            main.extend(rows)
            paired.extend(diffs)
            plot(pdf, name, rows, data)
            panels[name] = (rows,data)
    overview(panels)
    traits(panels)
    pd.DataFrame(main).to_csv(OUTPUT/'regions.csv', index=False)
    delta = pd.DataFrame(paired)
    delta.to_csv(OUTPUT/'paired.csv', index=False)
    means = delta.pivot_table(values='total_variation', index='dataset', columns='map')
    means.to_csv(OUTPUT/'summary.csv')
    print(means)
