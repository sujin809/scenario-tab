"""Replay the established 10k benchmark and fit the map on synthetic Type 1 only."""
import os,sys
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark import Dataset,Sampler,title,SEED,pair_tvd,c2st,tstr,exact_copy_rate,column_types,OneHotEncoder
import umap

def run(name):
    folder=Path(os.environ['OUT'])/title[name]
    folder.mkdir(exist_ok=True)
    d=Dataset(name)
    s=Sampler(d)
    frames=[s.sample(*spec)[0] for spec in d.specs if spec[0]==1]
    x=pd.concat(frames,ignore_index=True).sample(frac=1,random_state=SEED).drop(columns='uid').reset_index(drop=True)
    t,e=d.train,d.test
    assert len(x)==10000 and not x.isna().any().any()
    x.to_pickle(folder/'standard.pkl')
    a,b=d.disc(x),d.disc(e)
    auc,f1=tstr(a,b,d.target,d.pos)
    scores=dict(dataset=title[name],method='Ours',source='rerun',n=len(x),eval_n=len(e),
                pair=pair_tvd(a,b,list(t)),c2st=c2st(a.sample(len(b),random_state=1214),b),
                auc=auc,f1=f1,copy=exact_copy_rate(x,t))
    print(scores,flush=True)
    cat=[k for k,v in column_types(t).items() if v=='cat' and k!=d.target]
    num=[k for k in t if k not in cat+[d.target]]
    enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore',dtype=np.float32).fit(x[cat])
    q=x[num].quantile(.05)
    span=(x[num].quantile(.95)-q).where(lambda v:v>0,x[num].max()-x[num].min()).clip(lower=1)
    def vec(a):
        return np.column_stack([enc.transform(a[cat])*.5,((a[num]-q)/span).to_numpy(dtype=np.float32)])
    z,idx=np.unique(vec(x),axis=0,return_inverse=True)
    model=umap.UMAP(n_neighbors=30,min_dist=.12,random_state=1215,metric='manhattan',
                    n_jobs=1,n_epochs=180,compatibility_layout=True).fit(z)
    np.savez(folder/'standard_map.npz',type1=model.embedding_[idx],real=model.transform(vec(e)))
    return scores

if __name__=='__main__':
    base=Path(__file__).resolve().parent
    old=pd.read_csv(base.parent/'2026-12-27-relations/results/benchmark.csv')
    r=pd.DataFrame([run(k) for k in ['shoppers','adult','default']])
    pd.concat([old[old.method!='Ours'],r],ignore_index=True).sort_values('dataset',kind='stable').to_csv(base/'results/benchmark.csv',index=False)
