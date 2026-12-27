"""Offline external evaluator. Provides unsupervised evidence only to the K reviewer."""
from groups import Space,view,fit,seed
from sjds.common import load_meta,load_table
from sklearn.metrics import adjusted_rand_score, silhouette_score
import os
from pathlib import Path
import numpy as np
import pandas as pd
t=load_table(Path(os.environ['D']),load_meta('default')).drop(columns='default')
v=view('default',t)
z=Space(v).encode(v)
rnd=np.random.default_rng(seed)
ix=rnd.choice(len(z),2500,replace=False)
subs=[rnd.choice(len(z),int(.8*len(v)),replace=False) for _ in range(6)]
matrices=[Space(v.iloc[sub]).encode(v) for sub in subs]
metrics=[];medians=[]
for k in range(2,11):
    y=fit(z,k,seed).labels_
    stats=[]
    for j,(sub,new) in enumerate(zip(subs,matrices)):
        stats.append(adjusted_rand_score(y,fit(new[sub],k,seed+1+j).predict(new)))
    metrics.append(dict(K=k,ari=np.mean(stats),worst=min(stats),silhouette=silhouette_score(z[ix],y[ix]),
                  minimum=np.bincount(y).min(),min_fraction=np.bincount(y).min()/len(y)))
    prof=v.groupby(y).median()
    prof.insert(0,'n',np.bincount(y))
    prof.insert(0,'K',k)
    medians.append(prof)
    pd.DataFrame(metrics).to_csv('audit/k_review.csv',index=False)
    pd.concat(medians).to_csv('audit/k_profiles.csv',index=False)
    print(k,metrics[-1],flush=True)
