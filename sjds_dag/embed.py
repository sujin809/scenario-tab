"""Project all real training and synthetic rows in one shared 2D space."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sjds.common import column_types
from sklearn.preprocessing import OneHotEncoder
from umap import UMAP
from synthesis import Dataset,title

name=sys.argv[1]
d=Dataset(name)
t=d.train
out=Path(sys.argv[2])/title[name]
frames=[t]+[pd.read_csv(out/f'Type{k}.csv',dtype={k:str for k in t.select_dtypes('object')}) for k in (1,2,3)]
data=pd.concat([f.assign(kind=i,row_id=np.arange(len(f))) for i,f in enumerate(frames)],ignore_index=True)
types=column_types(t)
types[d.axis]='num'
cat=[k for k in t if types[k]=='cat']
num=[k for k in t if k not in cat]
q=t[num].quantile(.05)
s=t[num].quantile(.95)-q
s=s.where(s>0,t[num].max()-t[num].min()).clip(lower=1)
enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore',dtype=np.float32).fit(t[cat])
x=np.column_stack([enc.transform(data[cat])*.5,((data[num]-q)/s).to_numpy(dtype=np.float32)])
idx=np.random.default_rng(1215).permutation(len(x))
print("UMAP",name,x.shape,flush=True)
p=UMAP(n_components=2,n_neighbors=30,min_dist=.12,metric='manhattan',random_state=1215,n_jobs=1).fit_transform(x[idx])[np.argsort(idx)]
assert np.isfinite(p).all()
if np.ptp(p[:,0])<np.ptp(p[:,1]):p=p[:,::-1]
data[['x','y']]=p
data[['kind','row_id','x','y']].to_csv(out/'points.csv',index=False)
print("Done",name,flush=True)
