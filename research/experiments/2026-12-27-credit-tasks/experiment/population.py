"""Evaluator: derive histories known in August. No target selection or synthesis."""
from sjds.common import load_meta,load_table
from pathlib import Path
from groups import Space
import os
import pandas as pd
import numpy as np
months=[6,5,4,3,2]
def table():
    t=load_table(Path(os.environ['D']),load_meta('default'))
    assert len(t)==30000
    return t
def status(col):
    num=col.str.extract(r'^(\d+)',expand=False)
    return num.fillna(col.map({'no consumption':'-2','paid in full':'-1','revolving credit (minimum paid)':'0'})).astype(float)
def behavior(a):
    x={}
    for m in months:
        x['state'+str(m)]=status(a['PAY_'+str(m)])
        x['balance'+str(m)]=a['BILL_AMT'+str(m)]/a.LIMIT_BAL
        x['paid'+str(m)]=a['PAY_AMT'+str(m)]/a.LIMIT_BAL
    d=pd.DataFrame(x)
    assert np.isfinite(d.values).all()
    return d
def summary(a):
    d=behavior(a)
    s=d.filter(like='state').values
    b=d.filter(like='balance').values
    p=d.filter(like='paid').values
    return pd.DataFrame(dict(idle=(s==-2).mean(1),full=(s==-1).mean(1),roll=(s==0).mean(1),delay=(s>0).mean(1),
        usage=np.median(b,axis=1),positive=(b>0).mean(1),paid=(p>0).mean(1),last_idle=(s[:,-1]==-2),last_full=(s[:,-1]==-1),last_delay=(s[:,-1]>0),last_roll=(s[:,-1]==0)))
