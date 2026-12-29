"""Build evaluation-only folds before any new generation. Data stay outside git."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from tables import raw,TARGET
ROOT=Path(os.environ['NEW'])
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'2026-12-29-joint-regions'
NAMES=('Credit','Adult','Shoppers')
FOLDS=[(n,i) for i in range(5) for n in NAMES]


def prepare(name):
    z=np.load(Path(os.environ['SHARED_DIR'])/(name+'.npz'))
    real=z['real']
    km=KMeans(n_clusters=5,n_init=30,random_state=1227).fit(real)
    order=np.argsort(km.cluster_centers_[:,0])
    ids=np.argsort(order)[km.labels_]
    t=raw(name)
    fp=Path(os.environ['REAL'])/name
    for i in range(5):
        pd.testing.assert_frame_equal(t.loc[z['labels']==i].reset_index(drop=True),pd.read_pickle(fp/f'hidden{i}.pkl'))
    np.savez(ROOT/f'{name}_split.npz',real=real,labels=ids,centers=km.cluster_centers_[order])
    data=pd.read_csv(SOURCE/'results/features.csv').query('layout=="joint" and dataset==@name')
    records=[]
    # Duplicated predictors can have different coordinates if the original joint
    # fit used distinct copies. Remove training twins without altering the mask.
    features=t.drop(columns=[TARGET[name],'PageValues'],errors='ignore')
    keys=pd.MultiIndex.from_frame(features)
    for i,r in enumerate(data.itertuples()):
        out=ROOT/f'{name}_{i}'
        out.mkdir(exist_ok=True)
        mask=ids==i
        assert mask.sum()==r.group_size
        keep=~mask & ~keys.isin(keys[mask])
        assert not (keep&mask).any() and not keys[keep].isin(keys[mask]).any()
        a,b=np.flatnonzero(keep),np.flatnonzero(mask)
        np.savez(out/'indices.npz',train=a,test=b)
        t.loc[keep].reset_index(drop=True).to_pickle(out/'train.pkl')
        records.append(dict(dataset=name,fold=i,region=r.region,trait=r.common_feature,
                       total=len(t),train=len(a),held=len(b),dropped=len(t)-len(a)-len(b),
                       intersection=int(np.intersect1d(a,b).size)))
    return records


if __name__=='__main__':
    tab=pd.DataFrame([r for name in NAMES for r in prepare(name)])
    print(tab.to_string(index=False))
    tab.to_csv(HERE/'results/splits.csv',index=False)
