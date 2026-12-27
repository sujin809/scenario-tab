"""Evaluation only. Same 15-neighbor membership and 5-neighbor radius as the previous study."""
from sample_multi import *
from population import table,Space
from tasks import events
from scipy.spatial import cKDTree
from multiprocessing import get_context
import time
def one(g):
    start=time.time()
    true=table()
    y=np.load('hidden/cluster.npy')
    t=behavior(true)
    sp=Space(t); a=sp.encode(t)
    tree=cKDTree(a)
    h=a[y==g]
    rad=cKDTree(h).query(h,k=6)[0][:,5]
    proposals=read_designs(g)
    test=pd.read_pickle(f'hidden/{g}.pkl')
    design=measurements(test)
    task=['carry','limit','rebill','late','late'][g]
    eligible,event=events(test,2)[task]
    data=[]
    for seed in cfg['seeds']:
        for _ in range(300):
            if Path(f'saved/draw{g}_{seed}.npz').exists():break
            sleep(2)
        ids=np.load(f'saved/draw{g}_{seed}.npz')
        ix=np.unique(np.concatenate([ids[arm] for arm in sarms]))
        z=pd.read_pickle(f'pools/{g}_{seed}.pkl').iloc[ix].reset_index(drop=True)
        pts=sp.encode(behavior(z))
        idx=tree.query(pts,k=15)[1]
        inside=(y[idx]==g).sum(1)>=8
        feat=measurements(z)
        def covered(mask):
            return cKDTree(pts[mask&inside]).query(h)[0]<=rad+1.e-8
        hits={}
        masks={k:np.isin(ix,ids[k]) for k in sarms}
        near={}
        for arm in sarms:
            sel=masks[arm]
            hit=covered(sel)
            hits[arm]=hit
            near[arm]=inside[np.searchsorted(ix,ids[arm])]
            q=dict(group=g,task=task,seed=seed,arm=arm,held=len(h),inside=(sel&inside).sum(),covered=hit.sum(),
                eligible=eligible.sum(),eligible_hit=(eligible&hit).sum(),positive=(eligible&event).sum(),positive_hit=(eligible&event&hit).sum(),
                gain=(hit&~hits['type1']).sum(),lost=(~hit&hits['type1']).sum())
            if arm in ranks:
                prop=proposals[ranks.index(arm)]
                _,strict=stats(prop,feat)
                _,relevant=stats(prop,design)
                matched=covered(sel&strict)
                ref=covered(masks['type1']&strict)
                q.update(strict_near=(sel&inside&strict).sum(),strict_cover=matched.sum(),strict_base=ref.sum(),
                        real_match=relevant.sum(),strict_both=(matched&relevant).sum(),strict_both_base=(ref&relevant).sum())
            data.append(q)
        np.savez(f'saved/cov{g}_{seed}.npz',**hits)
        np.savez(f'saved/near{g}_{seed}.npz',**near)
        print('covered',g,seed,round(time.time()-start,2),flush=True)
    pd.DataFrame(data).to_csv(f'saved/metrics{g}.csv',index=False)
if __name__=='__main__':
    with get_context('fork').Pool(3) as pool:pool.map(one,[4,0,1,2,3])
    pd.concat([pd.read_csv(f'saved/metrics{g}.csv') for g in range(5)]).to_csv('audit/coverage.csv',index=False)
