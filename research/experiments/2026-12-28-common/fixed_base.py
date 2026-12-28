"""Fit only on Type 1. This map is for low-density priority, separate from the figure."""
from pathlib import Path
import os,pickle,time
from multiprocessing import get_context
import pandas as pd
import numpy as np
import umap
from tables import Space
from common_split import view,NAMES,DATA
OUT=Path(os.environ['OUT'])
def base(n,g):
    path=DATA/n/f'fold{g}'
    x=pd.read_pickle(path/'101_0.pkl')
    y=pd.read_pickle(path/'fresh.pkl')
    return pd.concat([x,y.iloc[:7000]],ignore_index=True),y.iloc[7000:].reset_index(drop=True)

def frozen(t,n):
    sp=Space(view(n,t.iloc[:3000]))
    x,i=np.unique(sp.encode(view(n,t.iloc[:3000])),axis=0,return_inverse=True)
    return sp,x,i

def project(xy,arr,mapper):
    z,idx=np.unique(arr,axis=0,return_inverse=True)
    lookup={k.tobytes():i for i,k in enumerate(xy)}
    where=np.array([lookup.get(row.tobytes(),-1) for row in z])
    points=mapper.embedding_[where].copy()
    mapper._input_distance_func='euclidean'
    missing=np.flatnonzero(where<0)
    for j in range(0,len(missing),7000):
        ix=missing[j:j+7000]
        points[ix]=mapper.transform(z[ix])
    return points[idx]

def fit(job):
    n,g=job
    dest=OUT/n/f'fold{g}'
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'fixed.npy').exists():return
    for _ in range(300):
        if (DATA/n/f'fold{g}'/'done').exists():break
        time.sleep(1)
    t,y=base(n,g)
    t.to_pickle(dest/'base.pkl')
    y.to_pickle(dest/'extra.pkl')
    sp,x,i=frozen(t,n)
    mapper=umap.UMAP(n_neighbors=30,min_dist=.12,n_jobs=1,n_epochs=180,random_state=1227,
                 transform_seed=1227,compatibility_layout=True).fit(x)
    with (dest/'map.pkl').open('wb') as f:pickle.dump(mapper,f)
    pts=project(x,sp.encode(view(n,t)),mapper)
    np.testing.assert_array_equal(pts[:3000],mapper.embedding_[i])
    np.save(dest/'fixed.npy',pts)
    print('fit',n,g,len(x),flush=True)
if __name__=='__main__':
    with get_context('fork').Pool(2) as p:list(p.imap_unordered(fit,[(n,g) for g in range(5) for n in NAMES]))
