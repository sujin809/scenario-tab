"""Shared helpers. No use of cluster membership or scenario ID as model features."""
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from groups import view
from sklearn.metrics import roc_auc_score,average_precision_score

SEEDS=(101,202,303,404,505)
def learner(seed,weight=1.0):
    return XGBClassifier(n_estimators=120,max_depth=4,learning_rate=.06,subsample=.85,
                         colsample_bytree=.9,min_child_weight=10,reg_lambda=5,
                         tree_method='hist',n_jobs=1,random_state=seed,scale_pos_weight=weight)

def regions(features,cuts):
    b=features.copy()
    for k,edges in cuts.items():
        b[k]=np.where(b[k].between(edges[0],edges[-1]),np.searchsorted(edges[1:-1],b[k]),-1)
    return b
def match(a,conditions):
    return a[list(conditions)].eq(pd.Series(conditions)).all(axis=1).to_numpy()

def synth(path,tr):
    x=pd.read_csv(path,dtype={k:str for k in tr.select_dtypes('object')},float_precision='round_trip')
    ids=x.pop('uid')
    assert list(x)==list(tr) and x.notna().all().all()
    return x,ids

def top_hits(y,score,k):
    # Expectation if customers tied at the boundary are sampled uniformly.
    cut=np.partition(score,-k)[-k]
    strict=score>cut
    tied=score==cut
    return float(y[strict].sum()+(k-strict.sum())*y[tied].mean())

def ranking(y,p):
    assert np.isfinite(p).all() and len(y)>0
    r=dict(n=len(y),positives=int(y.sum()),rate=y.mean(),
           ap=average_precision_score(y,p) if y.sum()>0 else np.nan,
           auc=roc_auc_score(y,p) if len(np.unique(y))>1 else np.nan)
    for pc in (5,10,20):
        k=max(1,len(y)*pc//100)
        h=top_hits(y,p,k)
        r.update({f'k{pc}':k,f'hits{pc}':h,f'precision{pc}':h/k,
                  f'recall{pc}':h/y.sum() if y.sum()>0 else np.nan})
    return r
