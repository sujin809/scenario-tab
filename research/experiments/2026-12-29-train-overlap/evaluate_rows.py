"""How many synthetic draws can actually account for a previously reported hit?"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from assess_mask import get_hits,raw,ROOT
from multiprocessing import get_context

DEST=Path(os.environ['DIAG'])


def recover(job):
    n,g=job
    dest=DEST/f'{n}_{g}_eligible.npy'
    if dest.exists():
        return
    base=ROOT/f'{n}_{g}'
    t=raw(n)
    group=np.load(ROOT/f'{n}_split.npz')['labels']==g
    z=pd.read_pickle(base/'two.pkl')
    covered,_,neighbors=get_hits(n,t,group)(z,np.zeros(len(z),bool))
    np.testing.assert_array_equal(covered,np.load(base/'reached.npz')['two'])
    eligible=np.zeros(len(z),bool)
    eligible[np.concatenate(neighbors)]=True
    np.save(dest,eligible)
    print(n,g,'synthetic rows close to masked real',eligible.sum(),'real hits',covered.sum(),flush=True)


if __name__=='__main__':
    jobs=[(n,i) for i in (3,2,1,4,0) for n in ('Shoppers','Adult','Credit')]
    with get_context('fork').Pool(int(os.environ.get('SUPPORT_WORKERS','2'))) as pool:
        list(pool.imap_unordered(recover,jobs,chunksize=1))
