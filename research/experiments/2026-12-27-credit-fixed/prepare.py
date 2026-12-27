"""Evaluator only. Make the split before there is a proposal. Input: UCI default.xls."""
from pathlib import Path
from sjds.common import load_table,load_meta
from groups import fit,Space,view,seed
import os,json
import numpy as np
import pandas as pd
def profile(t):
    v=t[[f'BILL_AMT{i}' for i in range(6,0,-1)]].to_numpy()/t.LIMIT_BAL.to_numpy()[:,None]
    h=v>=np.quantile(v,.75)
    return dict(n=len(t),upper_quartile=float(np.quantile(v,.75)),
           next_high_if_high=float(h[:,1:][h[:,:-1]].mean()),next_high_otherwise=float(h[:,1:][~h[:,:-1]].mean()),
           adjacent_high_pair_histogram=np.bincount((h[:,:-1]&h[:,1:]).sum(1),minlength=6).tolist())
if __name__=='__main__':
    m=load_meta('default')
    t=load_table(Path(os.environ['D']),m)
    v=view('default',t.drop(columns='default'))
    k=fit(Space(v).encode(v),5,seed)
    y=k.labels_
    assert list(np.bincount(y))==[6001,5961,5160,5936,6942]
    main=int(np.random.default_rng(1227).integers(5))
    for name in ['train','hidden','gen','audit','scores']: Path(name).mkdir(exist_ok=True)
    np.save('hidden/group.npy', y)
    for j in range(5):
        train=t[y!=j].reset_index(drop=True)
        train.to_pickle(f'train/{j}.pkl')
        t[y==j].reset_index(drop=True).to_pickle(f'hidden/{j}.pkl')
        p=profile(train.drop(columns='default'))
        Path(f'train/profile{j}.json').write_text(json.dumps(p,indent=2))
        if j==main:print(main,p)
