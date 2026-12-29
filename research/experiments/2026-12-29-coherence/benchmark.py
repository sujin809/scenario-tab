"""Experiment 1, recompute all scores and a joint embedding on frozen Type 1 draws."""
from pathlib import Path
import os
import pandas as pd
import numpy as np
from synthesis import Dataset,title
from sjds.evaluate import pair_tvd,c2st,tstr,exact_copy_rate
from sjds.common import column_types
from sklearn.preprocessing import OneHotEncoder
from umap import UMAP

HERE=Path(__file__).resolve().parent
NEXT=Path(os.environ['NEXT'])
CACHE=Path(os.environ['COH'])


def evaluate(key,n):
    d=Dataset(key)
    x=pd.read_pickle(NEXT/'data'/n/'standard.pkl')
    assert len(x)==10000
    pd.testing.assert_frame_equal(d.train,pd.read_pickle(NEXT/'train'/f'{n}_bench.pkl'))
    a,b=d.disc(x),d.disc(d.test)
    auc,f1=tstr(a,b,d.target,d.pos)
    rec=dict(dataset=n,method='Ours',source='frozen Type 1, rescored',n=len(x),eval_n=len(b),
             pair=pair_tvd(a,b,list(d.train)),c2st=c2st(a.sample(len(b),random_state=1214),b),
             auc=auc,f1=f1,copy=exact_copy_rate(x,d.train))
    print(rec,flush=True)
    categorical=[k for k,v in column_types(d.train).items() if v=='cat' and k!=d.target]
    nums=[k for k in d.train if k not in categorical+[d.target]]
    enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore',dtype=np.float32).fit(d.train[categorical])
    q=d.train[nums].quantile(.05)
    span=(d.train[nums].quantile(.95)-q).where(lambda v:v>0,d.train[nums].max()-d.train[nums].min()).clip(lower=1)
    frame=pd.concat([d.test,x],ignore_index=True)
    v=np.column_stack([enc.transform(frame[categorical])*.5,((frame[nums]-q)/span).to_numpy(dtype=np.float32)])
    order=np.random.default_rng(1215).permutation(len(v))
    model=UMAP(n_neighbors=30,min_dist=.12,random_state=1215,metric='manhattan',
               n_jobs=1,n_epochs=180,compatibility_layout=True)
    pos=model.fit_transform(v[order])[np.argsort(order)]
    np.savez(CACHE/f'{n}_bench.npz',real=pos[:len(b)],one=pos[len(b):])
    return rec


if __name__=='__main__':
    saved=pd.read_csv(HERE.parent/'2026-12-28-observed/results/benchmark.csv')
    for key,n in title.items():
        rec=evaluate(key,n)
        for k,val in rec.items():
            i=(saved.dataset==n)&(saved.method=='Ours')
            if k!='source' and isinstance(val,(float,int)):
                np.testing.assert_allclose(saved.loc[i,k],val,rtol=1e-7)
            saved.loc[i,k]=val
    saved.to_csv(HERE/'results/benchmark.csv',index=False)
