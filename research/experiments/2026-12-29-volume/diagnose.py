"""Describe projection and support after generating. No feedback into the scenarios."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from scipy.spatial import cKDTree

from evaluate_volume import BASE, BUDGETS
from more import OUT,SEEDS,ex
import fixed

folds=pd.read_csv(BASE/'folds.csv')
projected=[]
stability=[]
cases=[]
for n,table in folds.groupby('dataset'):
    archive=np.load(fixed.CACHE/f'{n}_fixed.npz')
    real,labels,old=archive['real'],archive['labels'],archive['synth']
    centers=KMeans(n_clusters=5,random_state=1227,n_init=30).fit(real)
    np.testing.assert_array_equal(centers.labels_,labels)
    for r in table.itertuples():
        g=r.fold
        folder=OUT/f'{n}_{g}'
        xy=np.concatenate([old[g],np.load(folder/'projected.npy')],axis=1)
        assert xy.shape==(2,30000,2) and np.isfinite(xy).all()
        inside=centers.predict(xy.reshape(-1,2)).reshape(2,-1)==g
        key=dict(dataset=n,fold=g,group=r.group)
        # Visual overlap only. Do not use the 2-D radius to decide a recovery.
        held=real[labels==g]
        radius=cKDTree(held).query(held,k=[6])[0][:,0]+1e-8
        for count in BUDGETS:
            one,two=inside[:,:count].sum(axis=1)
            near1,near2=[cKDTree(points[:count]).query(held)[0]<=radius for points in xy]
            projected.append(dict(**key,per_type=count,projected_type1=one,projected_type2=two,
                                  hidden=len(held),near_type1=near1.sum(),near_type2=near2.sum(),
                                  near_type2_only=(near2&~near1).sum()))
        masks=np.load(folder/'batches.npz')
        nine=np.array([masks['type2'][list(idx)].any(axis=0).sum()
                       for idx in combinations(range(10),3)])
        stability.append(dict(**key,min9=nine.min(),mean9=nine.mean(),max9=nine.max(),
                              full30=masks['type2'].any(axis=0).sum()))
        if (n,g) not in [('Adult',3),('Shoppers',1),('Shoppers',2)]:
            continue
        field,cond={
            ('Adult',3):('직종 미기재',lambda t:t.occupation.eq('?')),
            ('Shoppers',1):('브라우저 코드 1',lambda t:t.Browser.eq('1')),
            ('Shoppers',2):('주말 재방문',lambda t:t.Weekend.eq('True') & t.VisitorType.eq('Returning_Visitor')),
        }[n,g]
        for subset in ['train','hidden','ordinary','scenario']:
            if subset in ('train','hidden'):
                frame=pd.read_pickle(fixed.DATA/n/f'{subset}{g}.pkl')
            else:
                frame=pd.concat([pd.read_pickle((ex.dest((n,g,0)) if s in fixed.SEEDS else folder)/
                                                f'{subset}_{s}.pkl') for s in [*fixed.SEEDS,*SEEDS]])
            cases.append(dict(**key,field=field,subset=subset,rows=len(frame),matching=cond(frame).sum()))

for name,rows in [('projection',projected),('repeat',stability),('examples',cases)]:
    pd.DataFrame(rows).to_csv(Path('results')/f'{name}.csv',index=False)
