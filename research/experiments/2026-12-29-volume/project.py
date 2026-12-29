"""Project only the additional draws. Fail if the restored training layout has moved."""
import os
import time
from multiprocessing import get_context
import numpy as np
import pandas as pd
import fixed
from more import OUT, SEEDS


def project(name):
    from umap import UMAP
    archived = np.load(fixed.CACHE/f'{name}_fixed.npz')
    real, labels, old = fixed.inputs(name)
    x, rev = np.unique(real, axis=0, return_inverse=True)
    reducer = UMAP(n_neighbors=30, min_dist=.12, n_epochs=180, n_jobs=1,
                   random_state=1227, transform_seed=1227, compatibility_layout=True)
    fit = reducer.fit_transform(x)
    np.testing.assert_array_equal(labels, archived['labels'])
    np.testing.assert_array_equal(fit[rev], archived['real'])
    np.testing.assert_array_equal(fit[rev], np.load(fixed.DATA/name/'layout.npy'))
    print(name,'verified real coordinates',len(real),flush=True)
    known = {a.tobytes():b for a,b in zip(x,fit)}
    for a,b in zip(old.reshape(-1,x.shape[1]),archived['synth'].reshape(-1,2)):
        known.setdefault(a.tobytes(),b)
    sp = fixed.Space(fixed.view(name, fixed.raw(name)))
    for g in range(5):
        root = OUT/f'{name}_{g}'
        for i in range(1800):
            if (root/'checked').exists():
                break
            time.sleep(1)
        assert (root/'checked').exists()
        dest = root/'projected.npy'
        z = pd.concat([pd.read_pickle(root/f'{arm}_{s}.pkl')
                       for arm in ['ordinary','scenario'] for s in SEEDS],ignore_index=True)
        u,inv = np.unique(sp.encode(fixed.view(name,z)),axis=0,return_inverse=True)
        xy = np.array([known.get(a.tobytes(),[np.nan,np.nan]) for a in u],dtype=fit.dtype)
        missing = np.flatnonzero(np.isnan(xy[:,0]))
        if dest.exists():
            xy = np.load(dest).reshape(-1,2)[np.unique(inv,return_index=True)[1]]
        else:
            for batch in np.array_split(missing,max(1,int(np.ceil(len(missing)/15000)))):
                if len(batch):
                    xy[batch] = reducer.transform(u[batch])
        assert np.isfinite(xy).all()
        for a,b in zip(u[missing],xy[missing]):
            known[a.tobytes()] = b
        coords = xy[inv].reshape(2,len(SEEDS)*3000,2)
        np.save(dest,coords)
        print(name,g,'new positions',len(missing),flush=True)


if __name__ == '__main__':
    with get_context('fork').Pool(int(os.getenv('MAP_WORKERS',3))) as pool:
        pool.map(project, ['Credit','Adult','Shoppers'])
