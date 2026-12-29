"""Within a shared region, apply the same description to real and generated rows."""
from profile_groups import population, rules
from regions import LOCATIONS, fit, OUTPUT
import os
from pathlib import Path
import pandas as pd
import numpy as np


def evaluate(name):
    base=Path(os.environ['NEXT'])
    z=np.load(base/'shared-masks'/f'{name}.npz')
    # These are the display samples in 2026-12-28-shared-masks/project.py.
    folder=base/'data'/name/f"fold{int(z['rep'])}"/'0'
    a=pd.read_pickle(folder/'base.pkl')
    b=pd.concat([pd.read_pickle(folder/f'scenario_{s}.pkl')
                 for s in (101,202,303,404)],ignore_index=True).iloc[:10000]
    assert len(a)==len(b)==10000
    t,_,_=population(name)
    km=fit(z['real'])
    order=np.argsort(km.cluster_centers_[:,0])
    result=[dict(dataset=name, region=pos) for pos in LOCATIONS[name]]
    for group,frame,labels in [('real',t,km.labels_),('type1',a,km.predict(z['base1'])),
                                ('type2',b,km.predict(z['base2']))]:
        for item,k,(trait,mask) in zip(result,order,rules(name,frame)[1]):
            keep=labels==k
            assert item.setdefault('feature',trait)==trait and keep.sum()>0
            item[group+'_rows']=int(keep.sum())
            item[group+'_matches']=int(mask[keep].sum())
            item[group+'_pct']=100*mask[keep].mean()
    return result


if __name__=='__main__':
    out=pd.DataFrame([v for n in LOCATIONS for v in evaluate(n)])
    out.to_csv(OUTPUT/'generated_features.csv',index=False,float_format='%.5f')
