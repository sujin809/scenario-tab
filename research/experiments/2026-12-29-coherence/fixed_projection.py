"""Original map, all rows, no label-dependent movement or resizing."""
import os
from pathlib import Path
import time
import pandas as pd
import numpy as np
from project_new import map_for, legacy, NAMES

WORK=Path(os.environ['COH'])


def project(n,i):
    path=WORK/f'{n}_{i}'
    dest=path/'fixed90.npy'
    if dest.exists():return
    model,swap,src,tag,x,known=map_for(n)
    all_rows=pd.concat([pd.read_pickle(path/f) for f in ['two.pkl','more2.pkl','more3.pkl']],ignore_index=True)
    xx=legacy.encode(tag,src+[all_rows],n)
    np.testing.assert_array_equal(xx[:len(x)],x)
    v,inv=np.unique(xx[len(x):],axis=0,return_inverse=True)
    found=np.array([known.get(k.tobytes(),(np.nan,np.nan)) for k in v],dtype=np.float32)
    ids=np.random.default_rng(1227).permutation(np.flatnonzero(np.isnan(found[:,0])))
    for start in range(0,len(ids),15000):
        batch=ids[start:start+15000]
        proj=model.transform(v[batch])
        found[batch]=proj[:,::-1] if swap else proj
    result=found[inv]
    assert result.shape==(90000,2) and np.isfinite(result).all()
    np.save(dest,result)
    print('Projected',n,i,len(ids),flush=True)


if __name__=='__main__':
    for n in ['Shoppers','Credit','Adult']:
        for i in [3,0,1,2,4]:
            deadline=time.monotonic()+1800
            while not (WORK/f'{n}_{i}/increase.done').exists():
                if time.monotonic()>deadline:raise RuntimeError((n,i))
                time.sleep(2)
            project(n,i)
