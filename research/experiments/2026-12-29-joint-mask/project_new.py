"""Out-of-sample projection. Does not run until each fold's fitted draws are locked."""
import pickle, time
from functools import lru_cache
import numpy as np
import pandas as pd
from fixed_map import legacy, inputs, NEW, NAMES


@lru_cache(maxsize=3)
def map_for(n):
    with open(NEW/(n+'.model'),'rb') as f:
        model,swap=pickle.load(f)
    z,src=inputs(n)
    tag=legacy.VIEWS[n][-1]
    x=legacy.encode(tag,src,n)
    order=np.random.default_rng(1215).permutation(len(x))
    pos=model.embedding_[np.argsort(order)]
    np.testing.assert_array_equal(pos[:,::-1] if swap else pos,z['anchor'])
    known={}
    for v,p in zip(x,z['anchor']):known.setdefault(v.tobytes(),p)
    return model,swap,src,tag,x,known


def project(n,i,arm):
    out=NEW/f'{n}_{i}'
    path=out/f'{arm}_xy.npy'
    if path.exists():return
    model,swap,src,tag,x,known=map_for(n)
    df=pd.read_pickle(out/f'{arm}.pkl')
    xx=legacy.encode(tag,src+[df],n)
    np.testing.assert_array_equal(x,xx[:len(x)])
    v,inv=np.unique(xx[len(x):],axis=0,return_inverse=True)
    found=np.array([known.get(k.tobytes(),(np.nan,np.nan)) for k in v],dtype=np.float32)
    missing=np.flatnonzero(np.isnan(found[:,0]))
    # A single fixed transform seed, identical protocol for both arms.
    # Shuffle batches to avoid grouping points by their first column.
    ids=np.random.default_rng(1227).permutation(missing)
    for start in range(0,len(ids),15000):
        batch=ids[start:start+15000]
        proj=model.transform(v[batch])
        found[batch]=proj[:,::-1] if swap else proj
    result=found[inv]
    assert result.shape==(30000,2) and np.isfinite(result).all()
    np.save(out/f'{arm}_partial.npy',result)
    (out/f'{arm}_partial.npy').replace(path)
    print('Projected',n,i,arm,len(ids),flush=True)


if __name__=='__main__':
    jobs=[(n,i,k) for k in ('two','one') for n in NAMES for i in range(5)]
    deadline=time.monotonic()+3600
    while jobs:
        for j in jobs[:]:
            n,i,k=j
            if (NEW/f'{n}_{i}'/f'{k}.done').exists():
                project(n,i,k)
                jobs.remove(j)
                break
        else:
            if time.monotonic()>deadline:raise RuntimeError(jobs)
            time.sleep(2)
