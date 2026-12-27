"""Generator: receives only the four-group training table. No partition estimator."""
from pathlib import Path
import json,os
import numpy as np
import pandas as pd

cfg=json.loads(Path('scenario.json').read_text())
bills=['BILL_AMT'+str(i) for i in range(6,0,-1)]
pays=['PAY_AMT'+str(i) for i in range(5,0,-1)]
def ratio(a):
    return a[bills].to_numpy()/a.LIMIT_BAL.to_numpy()[:,None]
def threshold(t):
    return float(np.quantile(ratio(t),cfg['upper_quantile']))
def transitions(a,cut):
    b=a[bills].to_numpy()
    pay=a[pays].to_numpy()
    h=ratio(a)>=cut
    delay=a[['PAY_5','PAY_4','PAY_3','PAY_2','PAY_0']].apply(lambda s:s.str.contains('delay')).to_numpy()
    return (h[:,:-1]&h[:,1:]&(pay>0)&(pay<b[:,:-1])&~delay).sum(1)
