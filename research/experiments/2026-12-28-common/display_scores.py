"""Recovery at a fixed 20k budget including a no-density control."""
from common_split import view,NAMES,DATA
from tables import Space,raw,OUT
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
from collisions import flags,keyed
from multiprocessing import get_context
import numpy as np
import pandas as pd
import time,os

TAGS=['base','extra','plain','sparse']
def run(job):
    n,g=job
    folder=OUT/n/f'fold{g}'
    if (folder/'display_scores.csv').exists(): return
    if not (folder/'sparse.pkl').exists():return
    full=raw(n)
    hidden=np.load(DATA/n/'labels1227.npy')==g
    t=view(n,full)
    encoder=Space(t)
    z=encoder.encode(t).astype(float)
    h=z[hidden]
    tree=cKDTree(h)
    r=tree.query(h,k=[6])[0].ravel()
    frames=[pd.read_pickle(folder/f'{tag}.pkl') for tag in TAGS]
    keys=keyed(full.loc[~hidden,frames[0].columns])
    assert all(len(f)==10000 for f in frames)
    v,inv=np.unique(np.vstack([encoder.encode(view(n,x)) for x in frames]).astype(float),axis=0,return_inverse=True)
    if n=='Adult':
        near=NearestNeighbors(n_neighbors=15,algorithm='brute',n_jobs=1).fit(z).kneighbors(v,return_distance=False)
    else:near=cKDTree(z).query(v,k=15)[1]
    ok=hidden[near].sum(axis=1)>=8
    d,i=tree.query(v)
    close=ok&(d<=r[i]+1e-8)
    hits=[]
    for pos,(tag,ids,x) in enumerate(zip(TAGS,np.split(inv,4),frames,strict=True)):
        query=v[ids[ok[ids]]]
        inside=cKDTree(query).query(h)[0]<=r+1e-8
        if not pos:
            base=inside
            base_close=close[ids].sum()
        copies=int(flags(x,keys).sum())
        if tag in ['plain','sparse']:assert copies==0
        hits.append(dict(dataset=n,fold=g,arm=tag,held=len(h),alone=int(inside.sum()),
                         additional=int((inside & ~base).sum()),covered=int((inside|base).sum()),
                         coverage=(inside|base).mean(),precision=close[ids].mean(),
                         combined_precision=(close[ids].sum()+base_close)/20000 if pos else close[ids].mean(),
                         train_match=copies,unique=len(x.drop_duplicates()),feature_unique=len(np.unique(ids))))
    pd.DataFrame(hits).to_csv(folder/'display_scores.csv',index=False)
    print(n,g,[(a['arm'],a['covered']) for a in hits],flush=True)

if __name__=='__main__':
    jobs=[(n,g) for n in NAMES for g in range(5)]
    with get_context('fork').Pool(int(os.getenv('SCORE_WORKERS',2))) as group:list(group.imap_unordered(run,jobs))
    for tag in ['display_scores','display']:
        files=[OUT/n/f'fold{g}/{tag}.csv' for n,g in jobs]
        if all(f.exists() for f in files):pd.concat([pd.read_csv(f) for f in files]).to_csv(f'results/{tag}.csv',index=False)
