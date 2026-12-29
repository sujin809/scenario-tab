"""Replay the frozen reference projection for evaluation only."""
import os, pickle
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import pandas as pd
from embeddings import legacy
from tables import raw, SEEDS

NEW=Path(os.environ['NEW'])
NEXT=Path(os.environ['NEXT'])
NAMES=['Credit','Adult','Shoppers']


def inputs(n):
    z=np.load(NEXT/'shared-masks'/f'{n}.npz')
    f=NEXT/'data'/n/f"fold{int(z['rep'])}"/'0'
    train=raw(n).loc[z['labels']!=z['rep']].reset_index(drop=True)
    a=pd.read_pickle(f/'base.pkl')
    b=pd.concat([pd.read_pickle(f/f'scenario_{s}.pkl') for s in SEEDS+[404]],ignore_index=True).iloc[:10000]
    return z,[train,a,b]


def replay(n):
    out=NEW/(n+'.model')
    if out.exists():return
    z,src=inputs(n)
    x=legacy.encode(legacy.VIEWS[n][-1],src,n)
    order=np.random.default_rng(1215).permutation(len(x))
    model=legacy.UMAP(n_neighbors=30,min_dist=.12,random_state=1215,metric='manhattan',
                      n_jobs=1,compatibility_layout=True)
    print('Replaying',n,len(x),flush=True)
    y=model.fit_transform(x[order])[np.argsort(order)]
    swap=np.ptp(y[:,0])<np.ptp(y[:,1])
    np.testing.assert_array_equal(y[:,::-1] if swap else y,z['anchor'])
    model._input_distance_func='manhattan'
    with out.with_suffix('.tmp').open('wb') as fp:pickle.dump((model,swap),fp)
    out.with_suffix('.tmp').rename(out)
    print('Frozen',n,len(y),flush=True)


if __name__=='__main__':
    with get_context('fork').Pool(2) as pool:
        pool.map(replay,NAMES,chunksize=1)
