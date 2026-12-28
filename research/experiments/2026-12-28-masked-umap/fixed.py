"""Project the frozen blind draws onto the UMAP used to define the original folds."""
import os
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import pandas as pd
from common_split import view, DATA, NAMES, SIZES
from tables import raw, Space, SEEDS, OUT

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ['CHECK'])
BASE = HERE.parent/'2026-12-28-expansion'
EXAMPLES = {'Credit':0, 'Adult':0, 'Shoppers':2}

def inputs(name):
    data = raw(name)
    v = view(name,data)
    assert v.shape == (len(data),SIZES[name])
    sp = Space(v)
    real = sp.encode(v)
    labels = np.load(DATA/name/'labels1227.npy')
    assert set(labels) == set(range(5))
    draws = []
    for g in range(5):
        folder = OUT/name/f'fold{g}'/'0'
        for prefix, mask in [('hidden',labels==g),('train',labels!=g)]:
            pd.testing.assert_frame_equal(pd.read_pickle(DATA/name/f'{prefix}{g}.pkl'),
                                          data[mask].reset_index(drop=True))
        arms = []
        for arm in ('ordinary','scenario'):
            frames = [pd.read_pickle(folder/f'{arm}_{s}.pkl') for s in SEEDS]
            assert [len(x) for x in frames] == [3000]*3
            arms.append(sp.encode(view(name, pd.concat(frames,ignore_index=True))))
        draws.append(arms)
    return real,labels,np.array(draws)

def project(name):
    from umap import UMAP
    real,labels,draws = inputs(name)
    xy = np.load(DATA/name/'layout.npy')
    # Deduplicate explicitly so transform uses the same index as the fit.
    x,rev = np.unique(real,axis=0,return_inverse=True)
    reducer = UMAP(n_neighbors=30,min_dist=.12,n_epochs=180,n_jobs=1,
                   random_state=1227,transform_seed=1227,compatibility_layout=True)
    fitted = reducer.fit_transform(x)
    print(name, 'maximum difference from original',np.max(np.abs(fitted[rev]-xy)),flush=True)
    np.testing.assert_array_equal(fitted[rev],xy)
    points,inv = np.unique(draws.reshape(-1,x.shape[1]),axis=0,return_inverse=True)
    known = {v.tobytes():i for i,v in enumerate(x)}
    loc = np.array([known.get(p.tobytes(),-1) for p in points])
    result = fitted[loc].copy()
    missing = np.flatnonzero(loc<0)
    for batch in np.array_split(missing, max(1,int(np.ceil(len(missing)/15000)))):
        if len(batch):
            result[batch] = reducer.transform(points[batch])
    syn = result[inv].reshape(5,2,9000,2)
    assert np.isfinite(syn).all()
    np.savez_compressed(CACHE/f'{name}_fixed.npz',real=xy,labels=labels,synth=syn)
    print(name,'projected',syn.shape,flush=True)

if __name__=='__main__':
    with get_context('fork').Pool(3) as pool:
        pool.map(project,NAMES)
