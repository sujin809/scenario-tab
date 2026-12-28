"""Display-only shared fits. One training table per panel, and one Type 2 colour."""
from design import *
import importlib.util,time
from multiprocessing import get_context
from maps_types import diagnostic
from tables import raw

old_spec=importlib.util.spec_from_file_location('map_previous',HERE.parent/'2026-12-28-verified-scenarios/maps.py')
legacy=importlib.util.module_from_spec(old_spec)
old_spec.loader.exec_module(legacy)
MAPS=RUN/'maps'

def compute(job):
    n,tag=job
    key=(n,REP[n],0)
    d=dest(key)
    for _ in range(1200):
        if (d/'draw.done').exists():break
        time.sleep(2)
    path=MAPS/f'{n}_{tag}.npz'
    if not path.exists():
        real=raw(n)
        train=fit_table(key)
        held=np.load(h.SRC/n/'labels1227.npy')==REP[n]
        pd.testing.assert_frame_equal(train,real[~held].reset_index(drop=True))
        one=evaluation_base(key)
        # 9,000 experimental rows plus 1,000 from the preset fourth display seed.
        z=pd.concat([pd.read_pickle(d/f'scenario_{s}.pkl') for s in SEEDS]+
                    [pd.read_pickle(d/'scenario_404.pkl').iloc[:1000]],ignore_index=True)
        assert len(z)==len(one)==10000
        if tag=='fixed':
            xy=legacy.fixed(n,one,z,real)
            a,b,r=np.split(xy,[10000,20000])
        elif tag=='train':
            xy=legacy.shared(n,[train,one,z])
            r,a,b=np.split(xy,[-20000,-10000])
            held=np.zeros(len(r),bool)
        else:
            fn=diagnostic.joint if tag=='cluster' else diagnostic.attributes
            r,a,b=np.split(fn(n,real,one,z),[-20000,-10000])
        assert np.isfinite(np.vstack([r,a,b])).all() and len(r)==len(held)
        np.savez_compressed(path,real=r,type1=a,type2=b,hidden=held)
    v=np.load(path)
    a,b=v['type1'],v['type2']
    print(n,tag,flush=True)
    return dict(dataset=n,fold=REP[n],view=tag,real=len(v['real']),type1=len(a),type2=len(b),
                low_map=legacy.low(a,b))

if __name__=='__main__':
    jobs=[(n,tag) for tag in ['train','cluster','all','fixed'] for n in ['Adult','Credit','Shoppers']]
    with get_context('fork').Pool(int(os.getenv('MAP_WORKERS',1))) as pool:
        pd.DataFrame(pool.map(compute,jobs,chunksize=1)).to_csv(R/'map_metrics.csv',index=False)
