"""Run from LLMTab/sjds_v3 with that folder first on PYTHONPATH."""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from synthesis import Dataset, Sampler, title, SEED
from sjds.evaluate import pair_tvd, c2st, tstr, exact_copy_rate
from sklearn.preprocessing import OneHotEncoder
from sjds.common import column_types

def benchmark(name):
    dest=Path(os.environ['OUT'])/title[name]
    dest.mkdir(exist_ok=True)
    d=Dataset(name)
    s=Sampler(d)
    frames=[s.sample(*spec)[0] for spec in d.specs if spec[0]==1]
    x=pd.concat(frames,ignore_index=True).sample(frac=1,random_state=SEED).drop(columns='uid').reset_index(drop=True)
    t,e=d.train,d.test
    assert len(x)==10000 and not x.isna().any().any()
    x.to_pickle(dest/'standard.pkl')
    a,b=d.disc(x),d.disc(e)
    auc,f1=tstr(a,b,d.target,d.pos)
    scores=dict(dataset=title[name],method='Adaptive DAG',source='rerun',n=len(x),eval_n=len(e),
                pair=pair_tvd(a,b,list(t)),c2st=c2st(a.sample(len(b),random_state=1214),b),
                auc=auc,f1=f1,copy=exact_copy_rate(x,t))
    print(scores,flush=True)
    pd.DataFrame([scores]).to_csv(dest/'benchmark.csv',index=False)
    # A balanced map of the real evaluation table and generated rows, excluding the label.
    import umap
    cat=[k for k,v in column_types(t).items() if v=='cat' and k!=d.target]
    num=[k for k in t if k not in cat+[d.target]]
    a=pd.concat([e,x.sample(len(e),random_state=1214)],ignore_index=True)
    enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore',dtype=np.float32).fit(t[cat])
    q=t[num].quantile(.05)
    span=(t[num].quantile(.95)-q).where(lambda v:v>0,t[num].max()-t[num].min()).clip(lower=1)
    z=np.column_stack([enc.transform(a[cat])*.5,((a[num]-q)/span).to_numpy(dtype=np.float32)])
    order=np.random.default_rng(1215).permutation(len(a))
    u=umap.UMAP(n_neighbors=30,min_dist=.12,random_state=1215,metric='manhattan',
                n_jobs=1,n_epochs=180,unique=True,compatibility_layout=True).fit_transform(z[order])
    np.save(dest/'standard_map.npy',u[np.argsort(order)])

if __name__=='__main__':
    for n in sys.argv[1:]:
        benchmark(n)
