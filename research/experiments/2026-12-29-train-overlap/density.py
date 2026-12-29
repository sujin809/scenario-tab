"""Use training distances in evaluation features, on the fixed map and on the refit."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
from split_data import raw, ROOT, NAMES
from common_split import view
from tables import Space

CACHE=Path(os.environ['DIAG'])
OLD=Path(__file__).resolve().parent.parent/'2026-12-29-joint-mask/results'


def read(n,i,kind):
    data=ROOT/f'{n}_{i}'
    ix=np.load(data/'indices.npz')
    a,b=ix['train'],ix['test']
    if kind=='fixed':
        coords=np.load(ROOT/f'{n}_split.npz')['real']
        return coords[a],coords[b],np.load(data/'two_xy.npy')
    if kind=='joint':
        return np.split(np.load(CACHE/f'{n}_{i}_joint.npy'),[len(a),len(a)+len(b)])
    assert kind=='features'
    real=raw(n)
    train=pd.read_pickle(data/'train.pkl')
    pd.testing.assert_frame_equal(train,real.iloc[a].reset_index(drop=True))
    frames=[view(n,t) for t in (train,real.iloc[b],pd.read_pickle(data/'two.pkl'))]
    space=Space(frames[0])
    return [space.encode(x).astype(np.float64) for x in frames]


def radii(ref,q,k=30):
    if ref.shape[1]==2:
        return cKDTree(ref).query(q,k=[5,k])[0],cKDTree(ref).query(ref,k=[6,k+1])[0]
    model=NearestNeighbors(n_neighbors=k,n_jobs=1,algorithm='brute').fit(ref)
    def query(x):
        return model.kneighbors(x)[0][:,[4,k-1]]
    return query(q),query(None)


def mixing(train,two):
    # Equal sample sizes prevent class imbalance from determining the result.
    # Exact duplicates keep their multiplicity. Self is explicitly removed.
    rng=np.random.default_rng(1227)
    m=8000
    x=np.vstack([v[rng.choice(len(v),m,replace=False)] for v in (train,two)])
    perm=rng.permutation(len(x))
    x=x[perm]
    y=(perm>=m)
    if x.shape[1]==2:
        ix=cKDTree(x).query(x,k=31)[1]
        # There may be more than 30 tied points.
        ix=np.take_along_axis(ix,np.argsort(ix==np.arange(len(ix))[:,None],kind='stable')[:,:30],axis=1)
    else:
        ix=NearestNeighbors(n_neighbors=30,n_jobs=1,algorithm='brute').fit(x).kneighbors(return_distance=False)
    assert not (ix==np.arange(len(x))[:,None]).any()
    return float((y[ix]!=y[:,None]).mean())


def score(job):
    n,i,kind=job
    dest=CACHE/f'{n}_{i}_{kind}_metrics.npz'
    if dest.exists():
        return
    t,h,z=read(n,i,kind)
    assert len(z)==30000 and len(t)>=8000
    query,ref=radii(t,np.vstack([h,z]))
    values=dict(mixing=mixing(t,z))
    for j,k in enumerate((5,30)):
        for p in (90,95):
            threshold=np.percentile(ref[:,j],p)
            # Strict comparison at the cut to avoid labelling all ties as sparse.
            flag=query[:,j]>threshold
            key=f'k{k}_p{p}'
            values[key+'_train']=np.mean(ref[:,j]>threshold)
            values[key+'_held']=np.mean(flag[:len(h)])
            values[key+'_two']=np.mean(flag[len(h):])
            if k==30 and p==90:
                values['sparse']=flag[len(h):]
    np.savez(dest,**values)
    print(n,i,kind,'sparse',round(values['k30_p90_two'],4),'hidden',round(values['k30_p90_held'],4),
          'mixing',round(values['mixing'],4),flush=True)


if __name__=='__main__':
    import sys
    for kind in sys.argv[1:]:
        for i in (3,0,1,2,4):
            for n in ['Shoppers','Credit','Adult']:
                score((n,i,kind))
