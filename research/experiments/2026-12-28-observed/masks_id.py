"""Keep the original real fit and the archived Type 2 coordinates on the five-mask view."""
from pathlib import Path
from multiprocessing import get_context
from frozen import design, R, WORK, OLD_RUN, NAMES, pd, os
import numpy as np
import fixed

def project(n):
    from umap import UMAP
    dest=WORK/'check'/f'{n}_fixed.npz'
    if dest.exists():return
    cache=Path(os.environ.get('OLD_MAPS',WORK/'previous'))
    path=cache/dest.name
    if not path.exists():
        cache=WORK/'previous'
        cache.mkdir(exist_ok=True)
        path=cache/dest.name
        old=(fixed.OUT,fixed.CACHE)
        fixed.OUT,fixed.CACHE=OLD_RUN/'data',cache
        fixed.project(n)
        fixed.OUT,fixed.CACHE=old
    saved=np.load(path)
    real,lab,draws=fixed.inputs(n)
    xy=saved['real']
    np.testing.assert_array_equal(lab,saved['labels'])
    np.testing.assert_array_equal(xy,np.load(fixed.DATA/n/'layout.npy'))
    x,rev=np.unique(real,axis=0,return_inverse=True)
    reducer=UMAP(n_neighbors=30,min_dist=.12,n_epochs=180,n_jobs=1,
                 random_state=1227,transform_seed=1227,compatibility_layout=True)
    fit=reducer.fit_transform(x)
    np.testing.assert_array_equal(fit[rev],xy)
    # Reuse the exact coordinates of every identical feature vector.
    known={z.tobytes():v for z,v in zip(x,fit)}
    oldout=fixed.OUT
    fixed.OUT=OLD_RUN/'data'
    _,_,before=fixed.inputs(n)
    fixed.OUT=oldout
    np.testing.assert_array_equal(draws[:,1],before[:,1])
    for z,v in zip(before.reshape(-1,x.shape[1]),saved['synth'].reshape(-1,2)):
        known[z.tobytes()]=v
    u,inv=np.unique(draws[:,0].reshape(-1,x.shape[1]),axis=0,return_inverse=True)
    coords=np.array([known.get(z.tobytes(),[np.nan,np.nan]) for z in u])
    missing=np.flatnonzero(np.isnan(coords[:,0]))
    for i in range(0,len(missing),15000):
        ix=missing[i:i+15000]
        coords[ix]=reducer.transform(u[ix])
    synth=saved['synth'].copy()
    synth[:,0]=coords[inv].reshape(5,9000,2)
    assert np.isfinite(synth).all()
    np.testing.assert_array_equal(synth[:,1],saved['synth'][:,1])
    np.savez_compressed(dest,real=xy,labels=lab,synth=synth)
    print(n,'verified previous real and Type 2 coordinates',len(missing),'new positions',flush=True)

def measure_folds():
    import measure
    # Use the new baseline and the new missed counts; Type 2 draw files are identical.
    measure.FROZEN=pd.DataFrame([pd.read_csv(design.dest(k)/'regions.csv').iloc[0] for k in design.JOBS
                                 if not k[2]]).set_index(['dataset','fold'])
    jobs=[(n,g,0) for n in NAMES for g in range(5)]
    with get_context('fork').Pool(2) as pool:
        records=pool.map(measure.evaluate, jobs, chunksize=1)
    for i,title in enumerate(('folds','examples')):
        df=pd.DataFrame([x[i] for x in records if x[i] is not None])
        prev=pd.read_csv(Path(os.environ['MASKS'])/'results'/f'{title}.csv')
        cols=['dataset','fold','group','hidden','per_type','type2']
        if not i:cols+=['matched','matched_reached']
        pd.testing.assert_frame_equal(df[cols],prev[cols])
        df.to_csv(R/f'{title}.csv',index=False)

if __name__=='__main__':
    import sys
    if '--project' in sys.argv:
        with get_context('fork').Pool(int(os.environ.get('MASK_WORKERS',1))) as pool:
            pool.map(project,NAMES)
    if '--measure' in sys.argv:measure_folds()
