"""Display only. Joint fit vs. original clustering layout with fixed coordinates."""
import os
import pickle
import time
from multiprocessing import get_context
from baseline import ROOT, VOL, NAMES, cached, frame, DATES, ex, fixed, np, pd


def ready(n,g):
    folder=ROOT/f'{n}_{g}'
    for _ in range(1200):
        if (folder/'complete').exists():
            return folder
        time.sleep(2)
    raise RuntimeError(folder)


def fresh(n,g):
    path=ready(n,g)
    return pd.concat([pd.read_pickle(path/f'new_{s}.pkl') for s in DATES[5:]],ignore_index=True)


def final(n,g):
    return pd.concat([frame(n,g,'scenario',5),fresh(n,g)],ignore_index=True)


def joint(n):
    from embeddings import legacy
    g=ex.REP[n]
    out=ROOT/f'{n}_joint.npz'
    if out.exists():
        return
    z=final(n,g)
    one=frame(n,g,'ordinary')
    train=ex.fit_table((n,g,0))
    assert len(z)==len(one)==30000
    print(n,g,'start joint fit',len(train),flush=True)
    xy=legacy.shared(n,[train,one,z])
    assert np.isfinite(xy).all()
    t,a,b=np.split(xy,[-60000,-30000])
    np.savez_compressed(out,real=t,type1=a,type2=b)
    print(n,g,'joint done',flush=True)


def cluster(n):
    with (ROOT/(n+'.model')).open('rb') as f:
        model,known=pickle.load(f)
    space=fixed.Space(fixed.view(n,fixed.raw(n)))
    def enc(t):
        return space.encode(fixed.view(n,t))
    for g in range(5):
        _,_,xy=cached(n,g)
        for i,arm in enumerate(('ordinary','scenario')):
            t=frame(n,g,arm)
            for a,b in zip(enc(t),xy[i]):
                known.setdefault(a.tobytes(),b)
    for g in sorted(range(5),key=lambda i:i!=ex.REP[n]):
        target=ROOT/f'{n}_{g}/new_xy.npy'
        z=fresh(n,g)
        u,inv=np.unique(enc(z),axis=0,return_inverse=True)
        coords=np.array([known.get(k.tobytes(),[np.nan,np.nan]) for k in u],dtype=np.float32)
        missing=np.flatnonzero(np.isnan(coords[:,0]))
        if target.exists():
            coords=np.load(target)[np.unique(inv,return_index=True)[1]]
        elif len(missing):
            coords[missing]=model.transform(u[missing])
        assert np.isfinite(coords).all()
        for v,k in zip(u[missing],coords[missing]):
            known[v.tobytes()]=k
        np.save(target,coords[inv])
        print(n,g,'projection done',len(missing),flush=True)


if __name__=='__main__':
    import sys
    task=sys.argv[1]
    with get_context('fork').Pool(int(os.getenv('MAP_JOBS',3))) as pool:
        pool.map({'joint':joint,'cluster':cluster}[task],NAMES,chunksize=1)
