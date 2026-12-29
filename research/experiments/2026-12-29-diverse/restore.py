"""Recover the clustering embedding and exact cached points before projecting new vectors."""
import os
import pickle
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import fixed

ROOT=Path(os.environ['EXTEND'])
VOL=Path(os.environ['VOLUME'])


def restore(n):
    from umap import UMAP
    dest=ROOT/(n+'.model')
    if dest.exists():
        return
    real,labels,original=fixed.inputs(n)
    cache=np.load(fixed.CACHE/f'{n}_fixed.npz')
    np.testing.assert_array_equal(cache['labels'],labels)
    x,inv=np.unique(real,axis=0,return_inverse=True)
    model=UMAP(n_neighbors=30,min_dist=.12,n_epochs=180,n_jobs=1,random_state=1227,
               transform_seed=1227,compatibility_layout=True)
    fitted=model.fit_transform(x)
    np.testing.assert_array_equal(fitted[inv],cache['real'])
    np.testing.assert_array_equal(fitted[inv],np.load(fixed.DATA/n/'layout.npy'))
    known={v.tobytes():p for v,p in zip(x,fitted)}
    for a,b in zip(original.reshape(-1,x.shape[1]),cache['synth'].reshape(-1,2)):
        known.setdefault(a.tobytes(),b)
    with dest.with_suffix('.temp').open('wb') as f:
        pickle.dump((model,known),f)
    dest.with_suffix('.temp').rename(dest)
    print(n,len(real),'exact coordinates',flush=True)


if __name__=='__main__':
    with get_context('fork').Pool(3) as pool:
        pool.map(restore,['Shoppers','Credit','Adult'])
