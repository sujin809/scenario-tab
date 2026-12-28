"""Design the benchmark from scratch, using the previously audited expanded view."""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import tables
from population import behavior
from tables import TARGET
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from umap import UMAP

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ['SRC'])
NAMES = ['Credit','Adult','Shoppers']
SIZES = dict(Credit=20,Adult=12,Shoppers=16)
def view(n,t):
    # Apply the same time cutoff and representation as the preceding sensitivity test.
    t = t.drop(columns=[TARGET[n],'PageValues'],errors='ignore')
    if n == 'Credit':
        x = t.drop(columns=['PAY_0','BILL_AMT1','PAY_AMT1'],errors='ignore')
        return pd.concat([behavior(x), x[['AGE','LIMIT_BAL','SEX','MARRIAGE','EDUCATION']]],axis=1)
    basic = tables.view(tables.DB[n],t)
    return pd.concat([basic,t.drop(columns=basic.columns)],axis=1)
def split(n):
    t=tables.raw(n)
    v=view(n,t)
    assert v.shape==(len(t),SIZES[n]) and not v.isna().any().any()
    folder=DATA/n
    folder.mkdir(exist_ok=True,parents=True)
    coords=tables.Space(v).encode(v)
    for seed in (1227,303):
        u=UMAP(n_neighbors=30,min_dist=.12,random_state=seed,n_jobs=1,n_epochs=180,
                  unique=True,compatibility_layout=True).fit_transform(coords)
        labels=KMeans(n_clusters=5,random_state=1227,n_init=30).fit_predict(u)
        assert np.isfinite(u).all() and len(np.unique(labels))==5
        np.save(folder/f'labels{seed}.npy',labels)
        print(n,seed,np.bincount(labels),flush=True)
        if seed==1227:
            first=labels
            np.save(folder/'layout.npy',u)
            assert pd.Series(labels).groupby(pd.util.hash_pandas_object(v,index=False)).nunique().max()==1
            for g in range(5):
                for tag,k in [('train',labels!=g),('hidden',labels==g)]:
                    t.loc[k].reset_index(drop=True).to_pickle(folder/f'{tag}{g}.pkl')
            (folder/'ready').touch()
        else:
            print('ARI',adjusted_rand_score(first,labels),flush=True)
if __name__=='__main__':split(sys.argv[1])
