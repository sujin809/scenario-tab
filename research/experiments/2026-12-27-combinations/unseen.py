"""Enumerate holes in 3-way support with no fitted partition or cluster labels."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sjds.common import load_meta,load_table

def describe(x):
    status=x[['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']]
    bills=x.filter(regex='^BILL_AMT')
    payments=x.filter(regex='^PAY_AMT')
    return pd.DataFrame(dict(age=x.AGE,limit=x.LIMIT_BAL,delays=status.apply(lambda v:v.str.contains('delay')).sum(1),
         full=status.eq('paid in full').sum(1),util=bills.median(axis=1)/x.LIMIT_BAL,
         activity=bills.gt(0).sum(1),paid=payments.median(axis=1)/x.LIMIT_BAL))
def bins(v):
    out=v.copy();edges={}
    for k,x in v.items():
        if x.nunique()>8:
            cuts=np.unique(x.quantile([.25,.50,.75],interpolation='lower').values)
            cuts=cuts[cuts<x.max()]
            edges[k]=[float(x.min()),*cuts.astype(float).tolist(),float(x.max())]
            out[k]=np.searchsorted(cuts,x)
    return out,edges
def find(t):
    records=[]
    for a,b,c in combinations(t.columns,3):
        ix=t[[a,b,c]].to_numpy().T
        freq=np.zeros(tuple(ix.max(axis=1)+1),dtype=int)
        np.add.at(freq,tuple(ix),1)
        ab,ac,bc=freq.sum(2),freq.sum(1),freq.sum(0)
        ok=(freq==0)&(ab[:,:,None]>=20)&(ac[:,None,:]>=20)&(bc[None,:,:]>=20)
        for i,j,l in zip(*np.where(ok)):
            support=[int(ab[i,j]),int(ac[i,l]),int(bc[j,l])]
            cond={a:int(i),b:int(j),c:int(l)}
            records.append(dict(conditions=cond,pair_support=support,all_support=0))
    return sorted(records,key=lambda r:(-min(r['pair_support']),tuple(r['conditions'].items())))
def read():
    m=load_meta('default')
    t=load_table(Path(m['file']),m)
    b,e=bins(describe(t.drop(columns=m['target'])))
    return m,t,b,e,find(b)
if __name__=='__main__':
    m,t,b,e,h=read()
    print(len(t),len(h),e,flush=True)
    for i,z in enumerate(h):print(i+1,z)
    Path(__file__).with_name('support.json').write_text(json.dumps(dict(edges=e,candidates=h),indent=2))
