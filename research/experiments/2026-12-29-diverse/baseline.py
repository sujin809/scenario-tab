"""Read-only control arm. No training or selection happens here."""
from pathlib import Path
import os
import pandas as pd
import numpy as np
import fixed
import expansion as ex
from more import SEEDS, OUT as VOL
from scipy.spatial import cKDTree
from reach import blind_test
from sklearn.cluster import KMeans

ROOT=Path(os.environ['EXTEND'])
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'2026-12-29-volume'/'results'
DATES=[*fixed.SEEDS,*SEEDS]
NAMES=['Credit','Adult','Shoppers']
JOBS=[(n,g) for g in [0,2,1,3,4] for n in NAMES]
OLD=pd.read_csv(PREV/'coverage.csv').query('per_type==30000').set_index(['dataset','fold'])


def frame(n,g,arm,count=10):
    def folder(s):
        return ex.dest((n,g,0)) if s in fixed.SEEDS else VOL/f'{n}_{g}'
    return pd.concat([pd.read_pickle(folder(s)/f'{arm}_{s}.pkl') for s in DATES[:count]],
                     ignore_index=True)


def cached(n,g):
    arc=np.load(fixed.CACHE/f'{n}_fixed.npz')
    extra=np.load(VOL/f'{n}_{g}/projected.npy')
    return arc['real'],arc['labels'],np.concatenate([arc['synth'][g],extra],axis=1)


def hits(n,g):
    a=np.load(VOL/f'{n}_{g}/batches.npz')
    return a['type1'].any(axis=0),a['type2'].any(axis=0)


def counts(n,g):
    real,labels,xy=cached(n,g)
    one,old=hits(n,g)
    actual,hit=blind_test((n,g,0))
    t1=frame(n,g,'ordinary')
    assert len(t1)==30000 and len(actual)==len(one)
    # Recheck the original per-batch decisions, including any exact distance ties.
    batch=[hit(t1.iloc[start:start+3000].reset_index(drop=True),np.arange(len(one)))[0]
           for start in range(0,len(t1),3000)]
    np.testing.assert_array_equal(np.logical_or.reduce(batch),one)
    x=real[labels==g]
    dist=cKDTree(x).query(x,k=[6])[0][:,0]+1e-8
    visible=cKDTree(xy[0]).query(x)[0]<=dist
    cen=KMeans(n_clusters=5,n_init=30,random_state=1227).fit(real)
    np.testing.assert_array_equal(cen.labels_,labels)
    in_region=cen.predict(xy[0])==g
    fields=list(t1)
    def equal_rows(tbl):
        original=pd.MultiIndex.from_frame(tbl[fields])
        return int(pd.MultiIndex.from_frame(t1).isin(original).sum())
    train=ex.fit_table((n,g,0))
    verify=pd.read_csv(PREV/'projection.csv').query('per_type==30000 and dataset==@n and fold==@g').iloc[0]
    assert in_region.sum()==verify.projected_type1 and visible.sum()==verify.near_type1
    return dict(dataset=n,fold=g,group=OLD.loc[n,g].group,hidden=len(x),type1=len(t1),
                type1_in_cluster=in_region.sum(),visible=visible.sum(),reached=one.sum(),
                visible_and_reached=(visible&one).sum(),visible_only=(visible&~one).sum(),
                recovered_only=(one&~visible).sum(),exact_train=equal_rows(train),
                exact_hidden=equal_rows(actual))


if __name__=='__main__':
    from multiprocessing import get_context
    with get_context('fork').Pool(2) as p:
        result=pd.DataFrame(p.starmap(counts,JOBS)).sort_values(['dataset','fold'])
    result.to_csv(HERE/'results/type1.csv',index=False)
    print(result.groupby('dataset').sum(numeric_only=True).to_string())
