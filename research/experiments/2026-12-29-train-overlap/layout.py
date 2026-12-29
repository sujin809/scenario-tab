"""Keep the original mask, input encoding, and synthetic rows. Refit only the map."""
from pathlib import Path
import os
from multiprocessing import get_context
import numpy as np
import pandas as pd
from fixed_map import legacy,NEW
from tables import raw
from umap import UMAP

CACHE=Path(os.environ['DIAG'])
JOBS=[(name,i) for i in (3,0,1,2,4) for name in ('Shoppers','Credit','Adult')]


def refit(job):
    name,i=job
    dest=CACHE/f'{name}_{i}_joint.npy'
    if dest.exists():
        return
    data=NEW/f'{name}_{i}'
    ix=np.load(data/'indices.npz')
    real=raw(name)
    z=pd.read_pickle(data/'two.pkl')
    # The table used to set scales for the published shared map stays unchanged.
    ref=np.load(Path(os.environ['SHARED_DIR'])/f'{name}.npz')
    original=real.loc[ref['labels']!=ref['rep']]
    parts=[real.iloc[ix['train']],real.iloc[ix['test']],z]
    x=legacy.encode(legacy.VIEWS[name][-1],[original]+parts,name)[len(original):]
    assert len(x)==sum(map(len,parts)) and len(z)==30000
    print('Start',name,i,len(x),flush=True)
    order=np.random.default_rng(1215).permutation(len(x))
    m=UMAP(n_neighbors=30,min_dist=.12,random_state=1215,metric='manhattan',
           n_jobs=1,compatibility_layout=True)
    y=m.fit_transform(x[order])[np.argsort(order)]
    if np.ptp(y[:,0])<np.ptp(y[:,1]):
        y=y[:,::-1]
    assert np.isfinite(y).all()
    np.save(dest,y)
    print('Done',name,i,flush=True)


if __name__=='__main__':
    with get_context('fork').Pool(int(os.environ.get('WORKERS','3'))) as pool:
        list(pool.imap_unordered(refit,JOBS,chunksize=1))
