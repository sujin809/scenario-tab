"""Rebuild only the published joint UMAP, check every position, then transform new rows."""
from pathlib import Path
from multiprocessing import get_context
import os, hashlib, time
import numpy as np
import pandas as pd
from frozen import WORK, NAMES, design, base
from embeddings import legacy
from tables import raw
from reach import rows, join

ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/'2026-12-28-observed'
DEST=Path(os.environ['SHARED_DIR'])
assert DEST.is_absolute() and DEST.resolve().is_relative_to(WORK.resolve())
DEST.mkdir(parents=True,exist_ok=True)

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def project(n):
    start=time.monotonic()
    rep=design.REP[n]
    key=n,rep,0
    real=raw(n)
    lab=np.load(design.h.SRC/n/'labels1227.npy')
    masks=lab==rep
    train=design.fit_table(key)
    pd.testing.assert_frame_equal(train,real[~masks].reset_index(drop=True))
    f=design.dest(key)
    one=base(key)
    two=join(rows(f,'scenario')+[pd.read_pickle(f/'scenario_404.pkl').iloc[:1000]])
    assert len(one)==len(two)==10000
    with np.load(WORK/'maps'/f'{n}_train.npz') as ref:
        r,a,b=[ref[k] for k in ('real','type1','type2')]
        assert not ref['hidden'].any()
    xy=np.vstack([r,a,b])
    tag=legacy.VIEWS[n][-1]
    inputs=[train,one,two]
    x=legacy.encode(tag,inputs,n)
    order=np.random.default_rng(1215).permutation(len(x))
    # Same rows in exactly the order used by legacy.shared. No extra points in fit.
    model=legacy.UMAP(n_neighbors=30,min_dist=.12,random_state=1215,metric='manhattan',
                      n_jobs=1,compatibility_layout=True)
    print(n,'replaying',len(x),flush=True)
    replay=model.fit_transform(x[order])[np.argsort(order)]
    swap=np.ptp(replay[:,0])<np.ptp(replay[:,1])
    if swap:replay=replay[:,::-1]
    np.testing.assert_array_equal(replay,xy)
    print(n,'matched',len(x),int(time.monotonic()-start),flush=True)
    # An exact record already in the fit retains its own coordinate even if repeated.
    # Extra feature vectors that match several anchors use the first in display order.
    groups=[]
    for g in range(5):
        path=design.dest((n,g,0))
        pd.testing.assert_frame_equal(design.fit_table((n,g,0)),real[lab!=g].reset_index(drop=True))
        pd.testing.assert_frame_equal(pd.read_pickle(design.h.SRC/n/f'hidden{g}.pkl'),
                                      real[lab==g].reset_index(drop=True))
        groups.extend([join(rows(path,s)) for s in ('ordinary','scenario')])
    pd.testing.assert_frame_equal(groups[2*rep+1],two.iloc[:9000])
    assert all(len(v)==9000 for v in groups)
    # The external encoder takes its categories and scales exclusively from train.
    full=legacy.encode(tag,inputs+[real[masks]]+groups,n)
    np.testing.assert_array_equal(full[:len(x)],x)
    extra=full[len(x):]
    uq,back=np.unique(extra,axis=0,return_inverse=True)
    lookup={}
    for idx,v in enumerate(x):lookup.setdefault(v.tobytes(),idx)
    ids=np.array([lookup.get(v.tobytes(),-1) for v in uq])
    coords=xy[ids].copy()
    missing=np.flatnonzero(ids<0)
    model._input_distance_func='manhattan'
    for i in range(0,len(missing),15000):
        ix=missing[i:i+15000]
        projected=model.transform(uq[ix])
        coords[ix]=projected[:,::-1] if swap else projected
    np.testing.assert_array_equal(model.embedding_[np.argsort(order)][:,::-1] if swap
                                  else model.embedding_[np.argsort(order)],xy)
    uv=coords[back]
    actual=np.empty((len(lab),2),dtype=xy.dtype)
    actual[~masks]=r
    actual[masks]=uv[:masks.sum()]
    synth=uv[masks.sum():].reshape(5,2,9000,2)
    synth[rep,1]=b[:9000]
    assert np.isfinite(synth).all() and np.isfinite(actual).all()
    np.testing.assert_array_equal(actual[~masks],r)
    np.testing.assert_array_equal(synth[rep,1],b[:9000])
    np.savez_compressed(DEST/f'{n}.npz',real=actual,labels=lab,synth=synth,
                        base1=a,base2=b,rep=rep,anchor=xy)
    print(n,'projected',len(missing),int(time.monotonic()-start),flush=True)
    return dict(dataset=n,features=int(tag[-2:]),train=len(r),type1=len(a),type2=len(b),
                hidden=int(masks.sum()),all_real=len(real),verified_coordinates=len(xy),
                max_displacement=float(np.abs(replay-xy).max()),unique_new_vectors=len(missing),
                anchor_sha256=digest(xy),replay_sha256=digest(replay))

if __name__=='__main__':
    with get_context('fork').Pool(3) as pool:
        data=pool.map(project,NAMES)
    pd.DataFrame(data).to_csv(ROOT/'results/coordinates.csv',index=False)
